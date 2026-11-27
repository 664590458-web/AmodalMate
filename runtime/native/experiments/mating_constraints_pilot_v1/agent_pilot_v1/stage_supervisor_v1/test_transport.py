import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from paths import ROOT, read
from transport import ConnectionFailure, Transport


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(dir=ROOT,prefix='transport_')
        self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)

    def mocks(self,status=200,body=None):
        session=MagicMock()
        response=session.post.return_value.__enter__.return_value
        response.status_code=status
        response.headers={'Content-Type':'text/event-stream'}
        value=body or dict(status='completed',output=[],usage={'total_tokens':12},model='test')
        response.iter_lines.return_value=[b'event: response.completed',b'data: '+json.dumps(
            dict(type='response.completed',response=value)).encode(),b'']
        return session

    def test_completed_response_reserved_redacted_and_persisted(self):
        session=self.mocks(body=dict(status='completed',output=[dict(text='fake-test-key')],usage={'total_tokens':12}))
        with patch('transport.requests.Session',return_value=session),patch('transport.read_codex_connection',return_value='fake-test-key'):
            result=Transport(self.directory).request([],[])
        self.assertNotIn('fake-test-key',json.dumps(result))
        self.assertEqual(read(self.directory/'api_ledger.json')[0]['status'],'completed')
        self.assertEqual(read(self.directory/'response_001.json'),result)
        self.assertEqual(session.post.call_count,1)

    def test_http_failure_not_retried_or_executed(self):
        session=self.mocks(status=522)
        with patch('transport.requests.Session',return_value=session),patch('transport.read_codex_connection',return_value='fake-test-key'):
            with self.assertRaises(ConnectionFailure):
                Transport(self.directory).request([],[])
        self.assertEqual(session.post.call_count,1)
        self.assertFalse((self.directory/'response_001.json').exists())
        self.assertEqual(read(self.directory/'api_ledger.json')[0]['status'],'failed')

    def test_call_budget_survives_restart(self):
        session=self.mocks()
        with patch('transport.requests.Session',return_value=session),patch('transport.read_codex_connection',return_value='fake-test-key'):
            Transport(self.directory,max_requests=1).request([],[])
            with self.assertRaises(ConnectionFailure):
                Transport(self.directory,max_requests=1).request([],[])
        self.assertEqual(session.post.call_count,1)

    def test_incomplete_model_response_rejected(self):
        session=self.mocks(body=dict(status='incomplete',output=[]))
        with patch('transport.requests.Session',return_value=session),patch('transport.read_codex_connection',return_value='fake-test-key'):
            with self.assertRaises(ConnectionFailure):
                Transport(self.directory).request([],[])
        self.assertFalse((self.directory/'response_001.json').exists())

    def test_controller_stops_after_two_rejected_actions(self):
        from backend import Backend
        from contracts import default_contract
        from controller import Controller
        from engine import Supervisor
        from memory import Memory
        engine=Supervisor.create(self.directory/'run',default_contract('Test target'),Memory(self.directory/'memory'))
        responses=[dict(output=[dict(type='function_call',call_id=str(index),name='execute_stage',
            arguments=json.dumps(dict(stage='invalid',parameters_json='{}',issue_id='')))]) for index in range(2)]
        transport=MagicMock()
        transport.calls=[]
        transport.request.side_effect=responses
        with patch('transport.Transport',return_value=transport):
            result=Controller(engine,Backend(engine)).live()
        self.assertEqual(transport.request.call_count,2)
        self.assertEqual(result['status'],'paused_controller_errors')
        self.assertEqual(engine.state['status'],'paused_controller_errors')
        with patch('transport.Transport',return_value=transport):
            Controller(engine,Backend(engine)).live(resume=True)
        self.assertEqual(transport.request.call_count,2)

    def test_pause_tool_stops_without_further_requests(self):
        from backend import Backend
        from contracts import default_contract
        from controller import Controller
        from engine import Supervisor
        from memory import Memory
        engine=Supervisor.create(self.directory/'run',default_contract('Test target'),Memory(self.directory/'memory'))
        transport=MagicMock()
        transport.calls=[]
        transport.request.return_value=dict(output=[dict(type='function_call',call_id='pause',name='pause_task',
            arguments=json.dumps(dict(reason='Insufficient evidence for a useful targeted correction')))])
        with patch('transport.Transport',return_value=transport):
            result=Controller(engine,Backend(engine)).live()
        self.assertEqual(result['status'],'paused_needs_evidence')
        self.assertEqual(transport.request.call_count,1)


if __name__=='__main__':
    unittest.main()
