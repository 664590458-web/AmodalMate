import http.client
import json
import ssl
import sys
import time

from agent_transport_v1 import ConnectionFailure, Transport as OriginalTransport, response_metadata
from common import SUP, object_hash, read, save


RETRY_DELAYS = (2, 5, 10)
RETRY_STATUSES = (408, 429, 502, 503, 504, 520)


class RequestUnavailable(ConnectionFailure):
    pass


class RequestBudgetExceeded(ConnectionFailure):
    pass


def policy():
    return dict(version='reliable_transport_v1', maximum_wire_requests_per_decision=4,
        statuses=list(RETRY_STATUSES), delays_seconds=list(RETRY_DELAYS),
        retry_truncated_stream_without_execution=True, completed_decisions_retried=False,
        tools_executed_only_after_complete_response=True, all_requests_count_against_frozen_budget=True)


def network_error(error):
    request_errors, request_tls = (), ()
    try:
        from requests import exceptions
        request_errors = (exceptions.ConnectionError, exceptions.Timeout, exceptions.ChunkedEncodingError)
        request_tls = (exceptions.SSLError,)
    except ImportError:
        pass
    if isinstance(error, (ssl.SSLError,) + request_tls):
        return False
    return isinstance(error, (ConnectionError, TimeoutError,
        http.client.RemoteDisconnected, http.client.IncompleteRead) + request_errors)


class StreamObservation:
    def __init__(self):
        self.terminal = False
        self.completed = False
        self.exhausted = False
        self.invalid = False
        self.byte_count = 0

    def lines(self, lines):
        pending = []
        for line in lines:
            self.byte_count += len(line)
            if self.byte_count > 2 * 1024 ** 2:
                self.invalid = True
                raise ValueError('Response exceeds existing stream envelope')
            if line.startswith(b'data:'):
                pending.append(line[5:].strip())
            elif not line and pending:
                data = b'\n'.join(pending)
                pending = []
                if data != b'[DONE]':
                    try:
                        event = json.loads(data)
                        kind = event.get('type')
                    except (ValueError, AttributeError):
                        self.invalid = True
                        raise ValueError('Invalid response event') from None
                    self.completed = self.completed or kind == 'response.completed'
                    self.terminal = self.terminal or kind in ('response.completed', 'response.failed', 'response.incomplete', 'error')
            yield line
        self.exhausted = True


class Transport(OriginalTransport):
    def __init__(self, *args, **kwargs):
        if str(SUP.parent) not in sys.path:
            sys.path.append(str(SUP.parent))
        super().__init__(*args, **kwargs)

    def persist(self):
        super().persist()
        path = self.directory / 'resource_usage.json'
        usage = read(path)
        usage['retry_policy'] = policy()
        save(path, usage)

    def request(self, items, tools):
        payload = dict(model='gpt-6-astra', input=items, tools=tools, parallel_tool_calls=False,
            max_output_tokens=8192, store=False, stream=True)
        if len(json.dumps(payload).encode()) > 4 * 1024 ** 2:
            raise ValueError('Review payload exceeds transport envelope')
        signature = object_hash(payload)
        first_index = len(self.calls) + 1
        for retry_index in range(len(RETRY_DELAYS) + 1):
            known = sum((row.get('usage') or {}).get('total_tokens', 0) for row in self.calls)
            if ((self.max_requests is not None and len(self.calls) >= self.max_requests)
                    or (self.max_known_tokens is not None and known >= self.max_known_tokens) or self.budget_guard()):
                raise RequestBudgetExceeded('Frozen resource budget prevents another network request')
            row = dict(index=len(self.calls) + 1, status='reserved', request_hash=signature,
                started_at=time.time(), decision_first_request=first_index, automatic_retries=retry_index,
                maximum_response_tokens=8192)
            self.calls.append(row)
            self.persist()
            session = None
            trace = StreamObservation()
            retryable = False
            try:
                base, key = self.connection_reader()
                session = self.session_factory()
                session.trust_env = False
                with session.post(base + '/responses', headers={'Authorization': 'Bearer ' + key,
                        'Content-Type': 'application/json'}, json=payload, timeout=(5, 180), stream=True,
                        allow_redirects=False) as response:
                    row.update(response_metadata(response))
                    retryable = response.status_code in RETRY_STATUSES
                    if response.status_code != 200 or 'text/event-stream' not in row['content_type']:
                        raise ConnectionFailure('Unaccepted HTTP response')
                    body = self.parser(trace.lines(response.iter_lines(chunk_size=256)))
                body = json.loads(json.dumps(body).replace(key, '[REDACTED]'))
                if body.get('status') != 'completed' or not isinstance(body.get('output'), list):
                    trace.invalid = True
                    raise ConnectionFailure('No complete executable decision')
                usage = {name: value for name, value in (body.get('usage') or {}).items()
                    if name in ('input_tokens', 'output_tokens', 'total_tokens') and type(value) is int and value >= 0}
                for name in ('input_tokens_details', 'output_tokens_details'):
                    details = (body.get('usage') or {}).get(name)
                    if isinstance(details, dict):
                        usage[name] = {field: value for field, value in details.items() if type(value) is int and value >= 0}
                row.update(status='completed', reported_model=body.get('model'), usage=usage)
                save(self.directory / ('response_%03d.json' % row['index']), body)
                return body
            except Exception as error:
                if not trace.terminal and not trace.invalid:
                    retryable = retryable or network_error(error) or trace.exhausted
                else:
                    retryable = False
                row.update(status='failed', error_class=type(error).__name__, tool_executed=False,
                    error_category=('transient_request_or_truncated_stream' if retryable else 'nonretryable_request_failure'),
                    partial_response_discarded=True, reported_usage_unknown=True,
                    retry_exhausted=retryable and retry_index == len(RETRY_DELAYS))
                if not retryable or retry_index == len(RETRY_DELAYS):
                    raise RequestUnavailable('Model decision unavailable: ' + row['error_category'] + '; ledger preserved') from None
                row['retry_delay_seconds'] = max(RETRY_DELAYS[retry_index], row.get('retry_after_seconds', 0))
            finally:
                if session is not None:
                    if hasattr(session, 'route_evidence'):
                        row['route_evidence'] = session.route_evidence
                    session.close()
                row['finished_at'] = time.time()
                self.persist()
            print(json.dumps(dict(event='model_request_retry', role=self.directory.name,
                failed_request=row['index'], next_attempt=retry_index + 2,
                delay_seconds=row['retry_delay_seconds'], tool_replayed=False)), flush=True)
            self.sleep(row['retry_delay_seconds'])
