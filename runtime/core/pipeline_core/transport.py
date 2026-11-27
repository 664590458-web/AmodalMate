import json
import os
import time
from agent_transport_v1 import ConnectionFailure, response_metadata
from reliable_transport_v1 import RETRY_DELAYS, RETRY_STATUSES, RequestBudgetExceeded, RequestUnavailable, network_error, policy
from .storage import object_hash, read, save
TRANSIENT_CODES = frozenset(('server_error', 'internal_server_error', 'internal_error', 'overloaded', 'overloaded_error', 'rate_limit_exceeded', 'rate_limit_error', 'timeout', 'request_timeout', 'upstream_timeout', 'service_unavailable'))

class StreamObservation:

    def __init__(self):
        self.terminal = False
        self.completed = False
        self.exhausted = False
        self.invalid = False
        self.byte_count = 0
        self.failure = None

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
                (data, pending) = (b'\n'.join(pending), [])
                if data != b'[DONE]':
                    try:
                        event = json.loads(data)
                        kind = event.get('type')
                    except (ValueError, AttributeError):
                        self.invalid = True
                        raise ValueError('Invalid response event') from None
                    self.completed = self.completed or kind == 'response.completed'
                    if kind in ('response.failed', 'response.incomplete', 'error'):
                        response = event.get('response') or {}
                        detail = event.get('error') or response.get('error') or response.get('incomplete_details') or {}
                        if not isinstance(detail, dict):
                            detail = {}
                        code = detail.get('code') or detail.get('type') or detail.get('reason') or event.get('code')
                        transient = code in TRANSIENT_CODES and (not self.completed)
                        self.failure = dict(event=kind, code=str(code)[:120] if code else None, retryable=transient, tool_executed=False, raw_message_retained=False)
                        self.terminal = not transient
                        self.exhausted = transient
                    elif kind == 'response.completed':
                        self.terminal = True
            yield line
        self.exhausted = True

class Transport:

    def __init__(self, directory, max_requests=None, max_known_tokens=None, soft_limits=None, budget_guard=None, session_factory=None, sleep=time.sleep, connection_reader=None, parser=None, observation_factory=None, now=None, request_metadata=None):
        self.observation_factory = observation_factory or StreamObservation
        self.now = now or time.time
        self.request_metadata = request_metadata
        self.directory = directory
        self.calls = read(directory / 'api_ledger.json') if (directory / 'api_ledger.json').exists() else []
        (self.max_requests, self.max_known_tokens) = (max_requests, max_known_tokens)
        self.soft_limits = soft_limits or {}
        self.budget_guard = budget_guard or (lambda : None)
        self.sleep = sleep
        if session_factory is None:
            import requests
            session_factory = requests.Session
        if connection_reader is None or parser is None:
            from .provider import connection, parse_events
            connection_reader = connection_reader or connection
            parser = parser or parse_events
        (self.session_factory, self.connection_reader, self.parser) = (session_factory, connection_reader, parser)

    def persist(self):
        trace = getattr(self, '_active_trace', None)
        if self.calls and self.calls[-1]['status'] == 'failed' and (trace is not None):
            self.calls[-1]['stream_observation'] = {name: getattr(trace, name) for name in ('terminal', 'completed', 'exhausted', 'invalid', 'byte_count')}
            if trace.failure:
                self.calls[-1]['stream_failure'] = trace.failure
        save(self.directory / 'api_ledger.json', self.calls)
        from .request_audit import record_usage
        record_usage(self.directory, self.calls)
        known = sum(((row.get('usage') or {}).get('total_tokens', 0) for row in self.calls))
        save(self.directory / 'resource_usage.json', dict(model_requests=len(self.calls), known_tokens=known, calls_without_reported_usage=sum(('usage' not in row for row in self.calls)), scope='All wire requests including failed retries; main-session tokens excluded', retry_policy=policy(), reported_cached_input_tokens=sum(((row.get('usage') or {}).get('input_tokens_details', {}).get('cached_tokens', 0) for row in self.calls))))

    def request(self, items, tools):
        payload = dict(model=os.environ.get('AMODAL_MATE_MODEL', 'gpt-6-astra'), input=items, tools=tools, parallel_tool_calls=False, max_output_tokens=8192, store=False, stream=True)
        if len(json.dumps(payload).encode()) > 4 * 1024 ** 2:
            raise ValueError('Review payload exceeds transport envelope')
        signature = object_hash(payload)
        first_index = len(self.calls) + 1
        for retry_index in range(len(RETRY_DELAYS) + 1):
            known = sum(((row.get('usage') or {}).get('total_tokens', 0) for row in self.calls))
            if self.max_requests is not None and len(self.calls) >= self.max_requests or (self.max_known_tokens is not None and known >= self.max_known_tokens) or self.budget_guard():
                raise RequestBudgetExceeded('Frozen resource budget prevents another network request')
            row = dict(index=len(self.calls) + 1, status='reserved', request_hash=signature, started_at=self.now(), decision_first_request=first_index, automatic_retries=retry_index, maximum_response_tokens=8192)
            if self.request_metadata is not None:
                row['attribution'] = self.request_metadata()
            from .request_audit import capture
            audit = capture(self.directory, payload, row['index'], row.get('attribution'), getattr(self, 'context_audit', None))
            if audit is not None:
                row['request_audit'] = audit
            self.calls.append(row)
            self.persist()
            session = None
            trace = self.observation_factory()
            self._active_trace = trace
            retryable = False
            try:
                (base, key) = self.connection_reader()
                session = self.session_factory()
                session.trust_env = False
                with session.post(base + '/responses', headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, json=payload, timeout=(5, 180), stream=True, allow_redirects=False) as response:
                    row.update(response_metadata(response))
                    retryable = response.status_code in RETRY_STATUSES
                    if response.status_code != 200 or 'text/event-stream' not in row['content_type']:
                        raise ConnectionFailure('Unaccepted HTTP response')
                    body = self.parser(trace.lines(response.iter_lines(chunk_size=256)))
                body = json.loads(json.dumps(body).replace(key, '[REDACTED]'))
                if body.get('status') != 'completed' or not isinstance(body.get('output'), list):
                    trace.invalid = True
                    raise ConnectionFailure('No complete executable decision')
                usage = {name: value for (name, value) in (body.get('usage') or {}).items() if name in ('input_tokens', 'output_tokens', 'total_tokens') and type(value) is int and (value >= 0)}
                for name in ('input_tokens_details', 'output_tokens_details'):
                    details = (body.get('usage') or {}).get(name)
                    if isinstance(details, dict):
                        usage[name] = {field: value for (field, value) in details.items() if type(value) is int and value >= 0}
                row.update(status='completed', reported_model=body.get('model'), usage=usage)
                save(self.directory / ('response_%03d.json' % row['index']), body)
                return body
            except Exception as error:
                if not trace.terminal and (not trace.invalid):
                    retryable = retryable or network_error(error) or trace.exhausted
                else:
                    retryable = False
                row.update(status='failed', error_class=type(error).__name__, tool_executed=False, error_category='transient_request_or_truncated_stream' if retryable else 'nonretryable_request_failure', partial_response_discarded=True, reported_usage_unknown=True, retry_exhausted=retryable and retry_index == len(RETRY_DELAYS))
                if not retryable or retry_index == len(RETRY_DELAYS):
                    raise RequestUnavailable('Model decision unavailable: ' + row['error_category'] + '; ledger preserved') from None
                row['retry_delay_seconds'] = max(RETRY_DELAYS[retry_index], row.get('retry_after_seconds', 0))
            finally:
                if session is not None:
                    if hasattr(session, 'route_evidence'):
                        row['route_evidence'] = session.route_evidence
                    session.close()
                row['finished_at'] = self.now()
                self.persist()
            print(json.dumps(dict(event='model_request_retry', role=self.directory.name, failed_request=row['index'], next_attempt=retry_index + 2, delay_seconds=row['retry_delay_seconds'], tool_replayed=False)), flush=True)
            self.sleep(row['retry_delay_seconds'])
