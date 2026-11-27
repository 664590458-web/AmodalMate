import json
from unittest.mock import patch

import reliable_transport_v1 as previous


TRANSIENT_CODES = frozenset(('server_error', 'internal_server_error', 'internal_error', 'overloaded',
    'overloaded_error', 'rate_limit_exceeded', 'rate_limit_error', 'timeout', 'request_timeout',
    'upstream_timeout', 'service_unavailable'))


class StreamObservation(previous.StreamObservation):
    def __init__(self):
        super().__init__()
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
                data, pending = b'\n'.join(pending), []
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
                        transient = code in TRANSIENT_CODES and not self.completed
                        self.failure = dict(event=kind, code=str(code)[:120] if code else None,
                            retryable=transient, tool_executed=False, raw_message_retained=False)
                        self.terminal = not transient
                        self.exhausted = transient
                    elif kind == 'response.completed':
                        self.terminal = True
            yield line
        self.exhausted = True


class Transport(previous.Transport):
    def persist(self):
        trace = getattr(self, '_active_trace', None)
        if self.calls and self.calls[-1]['status'] == 'failed' and trace is not None:
            self.calls[-1]['stream_observation'] = {name: getattr(trace, name)
                for name in ('terminal', 'completed', 'exhausted', 'invalid', 'byte_count')}
            if trace.failure:
                self.calls[-1]['stream_failure'] = trace.failure
        super().persist()

    def request(self, items, tools):
        def trace_factory():
            self._active_trace = StreamObservation()
            return self._active_trace
        with patch.object(previous, 'StreamObservation', trace_factory):
            return super().request(items, tools)
