"""Reader-facing checks. All provider traffic is replaced by an in-process fixture."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'runtime/core')]
from pipeline_core.layout import NATIVE
sys.path.insert(0, str(NATIVE))
from agent_transport_v1 import ConnectionFailure
from pipeline_core import entrypoint, provider
from pipeline_core.transport import Transport
from reliable_transport_v1 import RequestBudgetExceeded
import check
import prepare_case


class ReleaseTests(unittest.TestCase):
    def test_missing_source_writes_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'new/example'
            with self.assertRaisesRegex(ValueError, 'j1.0.0'):
                prepare_case.prepare(Path(directory), target)
            self.assertFalse(target.parent.exists())

    def test_refuse_to_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                prepare_case.prepare(Path(directory), Path(directory))

    def test_input_check_refuses_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'GT.json').touch()
            with self.assertRaises(ValueError):
                prepare_case.verify_inputs(root, {})

    def test_check_rejects_stale_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'asset').touch()
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                check.check_hashes(Path(directory), {'asset': '0' * 64})

    def test_four_roles(self):
        check.check_code()

    def test_no_implicit_batch_or_permission(self):
        with redirect_stderr(StringIO()):
            self.assertEqual(entrypoint.main(['preflight']), 2)
            self.assertEqual(entrypoint.main(['run', '--batch', str(NATIVE / 'batches/test'),
                                              '--authorization', 'absent']), 2)

    def test_no_standalone_evaluation_alias(self):
        from pipeline_core.binding import DispatchAuthorization
        from pipeline_core.evaluation_memory import validate_batch
        self.assertFalse(validate_batch({}, {'mode': 'canary'}, NATIVE))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'auth.json'
            path.write_text(json.dumps(dict(mode='frozen_test_ten', cases=['04731'], evaluation=True)))
            with self.assertRaisesRegex(ValueError, 'exactly ten'):
                DispatchAuthorization(path, NATIVE)

    def test_provider_rejects_unsafe_or_empty_configuration(self):
        for url, key in [('', 'dummy'), ('https://a.invalid/v1', ''), ('http://a.invalid/v1', 'x'),
                         ('https://user:pass@a.invalid', 'x'), ('https://a.invalid/?token=x', 'x'),
                         ('https://a.invalid/v1#fragment', 'x'), ('https://a.invalid', 'x\r\nx')]:
            with self.subTest(url=url), patch.dict(os.environ, {
                    'AMODAL_MATE_BASE_URL': url, 'AMODAL_MATE_API_KEY': key}, clear=True):
                with self.assertRaises(ValueError):
                    provider.connection()

    def test_partial_tool_stream_is_not_a_result(self):
        with self.assertRaises(ConnectionFailure):
            provider.parse_events([b'data: {"type":"response.output_item.done"}', b''])

    def test_fake_request_uses_selected_model_and_original_budget(self):
        calls = []

        class Response:
            status_code = 200
            headers = {'Content-Type': 'text/event-stream'}

            def __enter__(self): return self
            def __exit__(self, *args): return False
            def iter_lines(self, chunk_size):
                yield b'data: {"type":"response.completed","response":{"status":"completed","output":[]}}'
                yield b''

        class Session:
            def post(self, url, **kwargs):
                calls.append((url, self.trust_env, kwargs))
                return Response()

            def close(self): pass

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'AMODAL_MATE_BASE_URL': 'https://api.invalid/v1/', 'AMODAL_MATE_MODEL': 'fixture',
                'AMODAL_MATE_API_KEY': 'never-persist-this-dummy'}, clear=True):
            path = Path(directory) / 'agents/mm'
            path.mkdir(parents=True)
            client = Transport(path, max_requests=1, session_factory=Session)
            self.assertEqual(client.request([], [])['status'], 'completed')
            with self.assertRaises(RequestBudgetExceeded):
                client.request([], [])
            self.assertEqual(len(calls), 1)
            url, trust_env, request = calls[0]
            self.assertEqual(url, 'https://api.invalid/v1/responses')
            self.assertFalse(trust_env or request['allow_redirects'] or request['json']['store'])
            self.assertTrue(request['json']['stream'])
            self.assertEqual(request['json']['model'], 'fixture')
            for file in path.iterdir():
                self.assertNotIn(b'never-persist-this-dummy', file.read_bytes())
