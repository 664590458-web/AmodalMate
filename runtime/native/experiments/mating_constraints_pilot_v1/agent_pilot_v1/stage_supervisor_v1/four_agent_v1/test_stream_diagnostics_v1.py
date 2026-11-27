from io import BytesIO
import json
from pathlib import Path
import sys
import unittest

sys.path.append(str(Path(__file__).resolve().parents[2]))

from codex_transport import ConnectionFailure, parse_events
from provider_route_v1 import Response
from stream_diagnostics_v1 import StreamTrace, TracedResponse


def event(kind, **fields):
    return [b'data: ' + json.dumps(dict(type=kind, **fields)).encode(), b'']


class StreamTraceTests(unittest.TestCase):
    def run_parser(self, lines):
        trace = StreamTrace()
        try:
            result = parse_events(trace.observe(lines))
        except Exception as error:
            trace.finish(error)
            result = None
        else:
            trace.finish()
        return result, trace.data

    def test_completed_preserves_exact_body_and_usage(self):
        body = dict(status='completed', output=[dict(type='function_call', arguments='SECRET')],
            usage=dict(input_tokens=8, output_tokens=3, total_tokens=11))
        result, data = self.run_parser(event('response.completed', response=body))
        self.assertEqual(result, body)
        self.assertEqual(data['outcome'], 'completed')
        self.assertEqual(data['reported_usage']['total_tokens'], 11)
        self.assertNotIn('SECRET', json.dumps(data))

    def test_failed_records_code_without_error_message(self):
        result, data = self.run_parser(event('response.failed', response=dict(status='failed',
            error=dict(code='server_error', message='SECRET prompt and credentials'))))
        self.assertIsNone(result)
        self.assertEqual(data['outcome'], 'response.failed')
        self.assertEqual(data['remote_error_code'], 'server_error')
        self.assertNotIn('SECRET', json.dumps(data))

    def test_incomplete_distinguishes_token_limit(self):
        result, data = self.run_parser(event('response.incomplete', response=dict(status='incomplete',
            incomplete_details=dict(reason='max_output_tokens'), usage=dict(total_tokens=8192))))
        self.assertIsNone(result)
        self.assertEqual(data['outcome'], 'response.incomplete')
        self.assertEqual(data['incomplete_reason'], 'max_output_tokens')
        self.assertEqual(data['reported_usage']['total_tokens'], 8192)

    def test_error_event_records_allowlisted_code_only(self):
        result, data = self.run_parser(event('error', code='rate_limit_exceeded', message='SECRET'))
        self.assertIsNone(result)
        self.assertEqual(data['outcome'], 'error')
        self.assertEqual(data['remote_error_code'], 'rate_limit_exceeded')
        self.assertNotIn('SECRET', json.dumps(data))

    def test_unknown_remote_fields_do_not_leak(self):
        lines = event('SECRET') + event('response.failed', response=dict(status='SECRET',
            incomplete_details=dict(reason='SECRET'), error=dict(code='SECRET')))
        result, data = self.run_parser(lines)
        self.assertIsNone(result)
        self.assertNotIn('SECRET', json.dumps(data))
        self.assertEqual(data['event_counts']['other'], 1)

    def test_read_timeout_records_phase_and_recent_event(self):
        def lines():
            yield from event('response.in_progress')
            raise TimeoutError('SECRET')

        trace = StreamTrace()
        trace.data['http_status'] = 200
        with self.assertRaises(TimeoutError) as raised:
            parse_events(trace.observe(lines()))
        trace.finish(raised.exception)
        self.assertEqual(trace.data['outcome'], 'read_timeout')
        self.assertEqual(trace.data['last_event'], 'response.in_progress')
        self.assertNotIn('SECRET', json.dumps(trace.data))

    def test_invalid_json_is_not_remote_terminal_failure(self):
        result, data = self.run_parser([b'data: invalid SECRET', b''])
        self.assertIsNone(result)
        self.assertEqual(data['outcome'], 'invalid_event_json')
        self.assertNotIn('SECRET', json.dumps(data))

    def test_clean_eof_without_completed_is_not_accepted(self):
        trace = StreamTrace()
        stream = BytesIO(b'data: {"type":"response.in_progress"}\n\n')
        stream.status, stream.headers = 200, {}
        response = TracedResponse(Response(stream, None), trace)
        try:
            parse_events(trace.observe(response.iter_lines()))
        except ConnectionFailure as error:
            trace.finish(error)
        self.assertEqual(trace.data['outcome'], 'eof_without_accepted_completion')
        self.assertTrue(trace.data['clean_eof'])
        self.assertEqual(trace.data['bytes_received'], len(stream.getvalue()))

    def test_no_double_newline_retains_legacy_rejection(self):
        result, data = self.run_parser(event('response.completed', response=dict(status='completed', output=[]))[:-1])
        self.assertIsNone(result)
        self.assertTrue(data['unframed_data_at_eof'])
        self.assertNotIn('terminal_event', data)

    def test_multiline_crlf_and_heartbeat_preserve_stream(self):
        trace = StreamTrace()
        content = b': ping\r\n\r\ndata: {"type":"response.completed",\r\ndata: "response":{"status":"completed","output":[]}}\r\n\r\n'
        stream = BytesIO(content)
        stream.status, stream.headers = 200, {}
        response = TracedResponse(Response(stream, None), trace)
        body = parse_events(trace.observe(response.iter_lines()))
        self.assertEqual(body['status'], 'completed')
        self.assertEqual(trace.data['bytes_received'], len(content))
        self.assertEqual(trace.data['event_counts'], {'response.completed': 1})

    def test_observer_preserves_original_size_budget(self):
        result, data = self.run_parser([b'data: ' + b'x' * (2 * 1024 ** 2)])
        self.assertIsNone(result)
        self.assertTrue(data['event_observer_limit_reached'])
        self.assertEqual(data['error_class'], 'ConnectionFailure')

    def test_eof_and_done_without_complete_do_not_execute(self):
        result, data = self.run_parser(event('response.function_call_arguments.delta', delta='SECRET') + [b'data: [DONE]', b''])
        self.assertIsNone(result)
        self.assertTrue(data['done_marker'])
        self.assertFalse(data['tool_executed'])
        self.assertNotIn('SECRET', json.dumps(data))


if __name__ == '__main__':
    unittest.main(verbosity=2)
