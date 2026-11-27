import json
import time

from provider_route_v1 import Response


EVENT_TYPES = frozenset(('response.created', 'response.in_progress', 'response.completed',
    'response.failed', 'response.incomplete', 'error', 'response.output_item.added',
    'response.output_item.done', 'response.content_part.added', 'response.content_part.done',
    'response.output_text.delta', 'response.output_text.done', 'response.function_call_arguments.delta',
    'response.function_call_arguments.done', 'response.reasoning_summary_part.added',
    'response.reasoning_summary_part.done', 'response.reasoning_summary_text.delta',
    'response.reasoning_summary_text.done', 'response.reasoning_text.delta', 'response.reasoning_text.done'))
ERROR_CODES = frozenset(('server_error', 'internal_error', 'upstream_error', 'rate_limit_exceeded',
    'insufficient_quota', 'invalid_request_error', 'context_length_exceeded', 'model_not_found',
    'timeout', 'request_timeout', 'overloaded', 'content_filter'))


class StreamTrace:
    def __init__(self, clock=time.monotonic):
        self.clock, self.started = clock, clock()
        self.data = dict(version='stream_diagnostics_v1', bytes_received=0, chunks_received=0,
            line_bytes=0, lines_received=0, event_counts={}, clean_eof=False,
            tool_executed=False, raw_content_logged=False)
        self.pending = []
        self.pending_size = 0

    def elapsed(self):
        return round(self.clock() - self.started, 6)

    def chunk(self, content):
        now = self.elapsed()
        prior = self.data.get('last_byte_seconds', now)
        self.data.setdefault('first_byte_seconds', now)
        self.data.update(last_byte_seconds=now,
            largest_observed_chunk_gap_seconds=max(self.data.get('largest_observed_chunk_gap_seconds', 0), now - prior))
        self.data['bytes_received'] += len(content)
        self.data['chunks_received'] += 1

    def event(self, encoded):
        if encoded == b'[DONE]':
            self.data['done_marker'] = True
            return
        try:
            event = json.loads(encoded)
        except (ValueError, UnicodeError):
            self.data['invalid_event_json'] = True
            return
        if not isinstance(event, dict):
            self.data['invalid_event_shape'] = True
            return
        kind = event.get('type')
        kind = kind if isinstance(kind, str) and kind in EVENT_TYPES else 'other'
        counts = self.data['event_counts']
        counts[kind] = counts.get(kind, 0) + 1
        self.data.update(last_event=kind, last_event_seconds=self.elapsed())
        if kind in ('response.completed', 'response.failed', 'response.incomplete', 'error'):
            self.data['terminal_event'] = kind
            body = event.get('response')
            body = body if isinstance(body, dict) else event
            status = body.get('status')
            self.data['remote_status'] = status if status in ('completed', 'failed', 'incomplete') else 'other'
            error = body.get('error')
            error = error if isinstance(error, dict) else event
            code = error.get('code')
            self.data['remote_error_code'] = code if isinstance(code, str) and code in ERROR_CODES else 'unreported_or_other'
            details = body.get('incomplete_details')
            reason = details.get('reason') if isinstance(details, dict) else None
            self.data['incomplete_reason'] = reason if reason in ('max_output_tokens', 'content_filter') else 'unreported_or_other'
            usage = body.get('usage')
            if isinstance(usage, dict):
                reported = {name: value for name, value in usage.items()
                    if name in ('input_tokens', 'output_tokens', 'total_tokens') and type(value) is int and value >= 0}
                if reported:
                    self.data['reported_usage'] = reported

    def observe(self, lines):
        for line in lines:
            self.data['line_bytes'] += len(line)
            self.data['lines_received'] += 1
            if line.startswith(b'data:'):
                self.pending_size += len(line)
                if self.pending_size <= 2 * 1024 ** 2:
                    self.pending.append(line[5:].strip())
                else:
                    self.data['event_observer_limit_reached'] = True
                    self.pending = []
            elif not line:
                if self.pending:
                    self.event(b'\n'.join(self.pending))
                self.pending, self.pending_size = [], 0
            yield line
        self.data['unframed_data_at_eof'] = bool(self.pending_size)

    def finish(self, error=None):
        self.data['elapsed_seconds'] = self.elapsed()
        if 'last_byte_seconds' in self.data:
            self.data['seconds_since_last_byte'] = round(self.elapsed() - self.data['last_byte_seconds'], 6)
        if error is None:
            self.data['outcome'] = 'completed'
        else:
            self.data['error_class'] = type(error).__name__
            frames, traceback = [], error.__traceback__
            while traceback:
                frames.append(traceback.tb_frame.f_code.co_name)
                traceback = traceback.tb_next
            self.data['exception_functions'] = frames[-10:]
            if isinstance(error, TimeoutError):
                self.data['outcome'] = 'read_timeout' if self.data.get('http_status') == 200 else 'connection_or_headers_timeout'
            elif self.data.get('terminal_event') in ('response.failed', 'response.incomplete', 'error'):
                self.data['outcome'] = self.data['terminal_event']
            elif self.data.get('invalid_event_json'):
                self.data['outcome'] = 'invalid_event_json'
            elif self.data.get('clean_eof'):
                self.data['outcome'] = 'eof_without_accepted_completion'
            else:
                self.data['outcome'] = 'stream_or_parser_failure'
        return self.data


class TracedResponse(Response):
    def __init__(self, original, trace):
        super().__init__(original.response, original.connection)
        self.trace = trace

    def iter_content(self, chunk_size=1024):
        for chunk in super().iter_content(chunk_size):
            self.trace.chunk(chunk)
            yield chunk
        self.trace.data['clean_eof'] = True
