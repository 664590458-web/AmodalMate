import json
from pathlib import Path
import tempfile
import unittest

from agent_transport_v1 import ConnectionFailure, Transport
from common import HERE, read


class Response:
    def __init__(self, status, payload=b'{"error":"upstream connection failed"}', headers=None):
        self.status_code, self.payload = status, payload
        self.headers = headers or {'Content-Type': 'text/event-stream' if status == 200 else 'application/json'}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, **kwargs):
        yield self.payload

    def iter_lines(self, **kwargs):
        yield b'data: fake'


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.sent, self.sleeps = [], []

    def transport(self, statuses, **options):
        sent = self.sent
        responses = iter(statuses)

        class Session:
            def post(self, url, **kwargs):
                sent.append(kwargs['json'])
                value = next(responses)
                return value if isinstance(value, Response) else Response(value)

            def close(self):
                pass

        body = dict(status='completed', output=[dict(type='function_call', name='act_mm')], usage=dict(total_tokens=13))
        return Transport(self.directory, session_factory=Session, connection_reader=lambda: ('http://local/v1', 'private-fixture-key'),
            parser=options.pop('parser', lambda lines: body), sleep=self.sleeps.append, **options)

    def test_gateway_retry_same_payload_single_completed_response(self):
        transport = self.transport([502, 503, 200])
        result = transport.request([{'text': 'private prompt'}], [])
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.sent[0], self.sent[2])
        self.assertEqual(self.sleeps, [2, 5])
        self.assertEqual([row['status'] for row in transport.calls], ['failed', 'failed', 'completed'])
        self.assertEqual(len(list(self.directory.glob('response_*.json'))), 1)
        text = (self.directory / 'api_ledger.json').read_text()
        self.assertNotIn('private-fixture-key', text)
        self.assertNotIn('private prompt', text)
        self.assertEqual(read(self.directory / 'resource_usage.json')['model_requests'], 3)

    def test_bounded_failure_and_retry_after(self):
        transport = self.transport([Response(502, headers={'Retry-After': '9999'})] + [504] * 3)
        with self.assertRaises(ConnectionFailure):
            transport.request([], [])
        self.assertEqual(len(transport.calls), 4)
        self.assertEqual(self.sleeps, [30, 5, 10])
        self.assertTrue(transport.calls[-1]['retry_exhausted'])

    def test_no_retry_on_auth_or_partial_stream(self):
        for status in (401, 403, 429):
            transport = self.transport([status])
            before = len(self.sent)
            with self.assertRaises(ConnectionFailure):
                transport.request([], [])
            self.assertEqual(len(self.sent) - before, 1)
        def incomplete(lines):
            raise ValueError('Do not execute partial tool calls')
        transport = self.transport([200], parser=incomplete)
        before = len(self.sent)
        with self.assertRaises(ConnectionFailure):
            transport.request([], [])
        self.assertEqual(len(self.sent) - before, 1)

    def test_retries_respect_global_budget(self):
        transport = self.transport([502, 200], budget_guard=lambda: len(self.sent) >= 1)
        with self.assertRaisesRegex(ConnectionFailure, 'budget'):
            transport.request([], [])
        self.assertEqual(len(self.sent), 1)

    def test_completed_response_and_known_usage_not_retried(self):
        transport = self.transport([200], max_requests=1)
        transport.request([], [])
        with self.assertRaises(ConnectionFailure):
            transport.request([], [])
        self.assertEqual(read(self.directory / 'resource_usage.json')['known_tokens'], 13)

    def test_remote_error_text_not_logged(self):
        transport = self.transport([Response(502, payload=b'{"error":"SECRET request text"}')] + [200])
        transport.request([], [])
        self.assertNotIn('SECRET', (self.directory / 'api_ledger.json').read_text())
        self.assertEqual(transport.calls[0]['error_category'], 'http_502')


if __name__ == '__main__':
    unittest.main(verbosity=2)
