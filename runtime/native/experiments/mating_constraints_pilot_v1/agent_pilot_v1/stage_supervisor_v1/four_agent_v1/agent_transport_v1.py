import json
import re
import time

from common import object_hash, read, save


RETRY_DELAYS = (2, 5, 10)
RETRY_STATUSES = (502, 503, 504)


class ConnectionFailure(RuntimeError):
    pass


def policy():
    return dict(version='bounded_gateway_retry_v1', statuses=list(RETRY_STATUSES), delays_seconds=list(RETRY_DELAYS),
        maximum_wire_requests_per_decision=4, budget_checked_before_every_request=True,
        partial_streams_retried=False, credentials_logged=False,
        repeated_inference_may_have_unknown_usage=True, tools_executed_only_after_complete_response=True)


def response_metadata(response):
    result = dict(http_status=response.status_code, content_type=response.headers.get('Content-Type', '')[:100])
    for header in ('x-request-id', 'cf-ray'):
        value = response.headers.get(header, '')
        if re.fullmatch(r'[A-Za-z0-9_.:-]{1,160}', value):
            result[header.replace('-', '_')] = value
    retry_after = response.headers.get('Retry-After', '')
    if re.fullmatch(r'\d{1,4}', retry_after):
        result['retry_after_seconds'] = min(int(retry_after), 30)
    if response.status_code != 200:
        result['error_category'] = 'http_' + str(response.status_code)
        if response.status_code in RETRY_STATUSES:
            buffer = b''
            for chunk in response.iter_content(chunk_size=1024):
                buffer += chunk
                if len(buffer) > 4096:
                    break
            try:
                document = json.loads(buffer) if len(buffer) <= 4096 else {}
            except (ValueError, UnicodeDecodeError):
                document = {}
            if isinstance(document, dict) and document.get('error') == 'upstream connection failed':
                result['error_category'] = 'local_gateway_upstream_connection_failed'
    return result


class Transport:
    def __init__(self, directory, max_requests=None, max_known_tokens=None, soft_limits=None,
            budget_guard=None, session_factory=None, sleep=time.sleep, connection_reader=None, parser=None):
        self.directory = directory
        self.calls = read(directory / 'api_ledger.json') if (directory / 'api_ledger.json').exists() else []
        self.max_requests, self.max_known_tokens = max_requests, max_known_tokens
        self.soft_limits = soft_limits or {}
        self.budget_guard = budget_guard or (lambda: None)
        self.sleep = sleep
        if session_factory is None:
            import requests
            session_factory = requests.Session
        if connection_reader is None or parser is None:
            from codex_transport import LOCAL_BASE, parse_events, read_codex_connection
            connection_reader = connection_reader or (lambda: (LOCAL_BASE, read_codex_connection()))
            parser = parser or parse_events
        self.session_factory, self.connection_reader, self.parser = session_factory, connection_reader, parser

    def persist(self):
        save(self.directory / 'api_ledger.json', self.calls)
        known = sum((row.get('usage') or {}).get('total_tokens', 0) for row in self.calls)
        save(self.directory / 'resource_usage.json', dict(model_requests=len(self.calls), known_tokens=known,
            calls_without_reported_usage=sum('usage' not in row for row in self.calls),
            scope='All wire requests including failed retries; main-session tokens excluded', retry_policy=policy(),
            reported_cached_input_tokens=sum((row.get('usage') or {}).get('input_tokens_details', {}).get('cached_tokens', 0) for row in self.calls)))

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
                raise ConnectionFailure('Frozen resource budget prevents another network request')
            row = dict(index=len(self.calls) + 1, status='reserved', request_hash=signature, started_at=time.time(),
                decision_first_request=first_index, automatic_retries=retry_index, maximum_response_tokens=8192)
            self.calls.append(row)
            self.persist()
            session = None
            retryable = False
            try:
                base, key = self.connection_reader()
                session = self.session_factory()
                session.trust_env = False
                with session.post(base + '/responses', headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
                        json=payload, timeout=(5, 180), stream=True, allow_redirects=False) as response:
                    row.update(response_metadata(response))
                    retryable = response.status_code in RETRY_STATUSES
                    if response.status_code != 200 or 'text/event-stream' not in row['content_type']:
                        raise ConnectionFailure('Incomplete HTTP response')
                    body = self.parser(response.iter_lines(chunk_size=256))
                body = json.loads(json.dumps(body).replace(key, '[REDACTED]'))
                if body.get('status') != 'completed' or not isinstance(body.get('output'), list):
                    raise ConnectionFailure('Incomplete model response')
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
                row.update(status='failed', error_class=type(error).__name__, tool_executed=False)
                row.setdefault('error_category', 'connection_or_stream_failure')
                if not retryable or retry_index == len(RETRY_DELAYS):
                    row['retry_exhausted'] = retryable
                    raise ConnectionFailure('External model request failed: ' + row['error_category'] + '; ledger preserved') from None
                row['retry_delay_seconds'] = max(RETRY_DELAYS[retry_index], row.get('retry_after_seconds', 0))
            finally:
                if session is not None:
                    if hasattr(session, 'route_evidence'):
                        row['route_evidence'] = session.route_evidence
                    session.close()
                row['finished_at'] = time.time()
                self.persist()
            self.sleep(row['retry_delay_seconds'])
