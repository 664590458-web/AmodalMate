from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.append(str(Path(__file__).resolve().parents[2]))

from codex_transport import ConnectionFailure, parse_events
from common import HERE, read, save
from observed_provider_route_v1 import session_class
from provider_route_v1 import LOCAL_ENDPOINT


class ObservedRouteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'cache')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        save(self.directory / 'agents/assembly/api_ledger.json', [dict(index=8)])
        state = SimpleNamespace(directory=self.directory, role=lambda: 'assembly')
        self.session_type = session_class(SimpleNamespace(state=state), self.directory / 'reports')
        self.posts = []

    def session(self, content, status=200):
        posts = self.posts

        class Connection:
            def __init__(self, address):
                pass

            def connect(self):
                pass

            def request(self, *args, **kwargs):
                posts.append(args)

            def getresponse(self):
                response = BytesIO(content)
                response.status, response.headers = status, {'Content-Type': 'text/event-stream'}
                return response

            def close(self):
                pass

        return self.session_type(factory=Connection)

    def test_complete_stream_preserves_body_and_logs_metadata(self):
        body = dict(status='completed', output=[], usage=dict(total_tokens=2))
        content = b'data: ' + json.dumps(dict(type='response.completed', response=body)).encode() + b'\n\n'
        session = self.session(content)
        with redirect_stdout(StringIO()), session.post(LOCAL_ENDPOINT, headers={'Authorization': 'SECRET'},
                json={}, timeout=(5, 180), stream=True, allow_redirects=False) as response:
            self.assertEqual(parse_events(response.iter_lines()), body)
        record = read(self.directory / 'reports/transport/assembly_008.json')
        self.assertEqual(record['stream']['outcome'], 'completed')
        self.assertNotIn('SECRET', json.dumps(record))
        self.assertEqual(len(self.posts), 1)

    def test_failed_stream_remains_failed_without_retry(self):
        session = self.session(b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n')
        with self.assertRaises(ConnectionFailure), redirect_stdout(StringIO()):
            with session.post(LOCAL_ENDPOINT, headers={'Authorization': 'SECRET'}, json={},
                    timeout=(5, 180), stream=True, allow_redirects=False) as response:
                parse_events(response.iter_lines())
        record = read(self.directory / 'reports/transport/assembly_008.json')
        self.assertEqual(record['stream']['outcome'], 'response.failed')
        self.assertEqual(len(self.posts), 1)

    def test_http_error_body_not_consumed_by_observer(self):
        content = b'{"error":"upstream connection failed"}'
        session = self.session(content, status=502)
        with redirect_stdout(StringIO()), session.post(LOCAL_ENDPOINT, headers={'Authorization': 'SECRET'},
                json={}, timeout=(5, 180), stream=True, allow_redirects=False) as response:
            self.assertEqual(b''.join(response.iter_content()), content)


if __name__ == '__main__':
    unittest.main(verbosity=2)
