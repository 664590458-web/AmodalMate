import json
import subprocess
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from backend import Backend
from contracts import default_contract
from controller import Controller
from engine import Supervisor
from gate import RepairSupervisor, contract_v2
from paths import manifest, object_hash, read, save
from policy import independent_progress, progress_contract
from test_gate import GateTests
from transport import ConnectionFailure, Transport


class EmptyMemory:
    def lookup(self, stage, issues):
        return []

    def promote_completed(self, directory):
        pass


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE, prefix='test_progress_')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.contract = progress_contract(default_contract('Synthetic solid structure'))
        self.contract['stages'] = [row for row in self.contract['stages'] if row['id'] == 'solid']
        self.engine = Supervisor.create(self.directory/'run', self.contract, EmptyMemory())

    def produce_failure(self, boundary_edges, issue=None, version=0):
        parameters = {} if issue is None else dict(synthetic_version=version)
        if issue:
            self.engine.retrieve(issue['id'])
            self.engine.plan_rework(issue['id'], 'default', None, parameters,
                'Measured boundary defects require a different targeted repair.', ['evidence.boundary_edges'],
                'Apply this different synthetic correction and measure boundaries again.', 'closed_solid')
        attempt = self.engine.begin('solid', 'default', parameters, issue['id'] if issue else None)
        save(self.engine.directory/attempt['id']/'artifact.json', dict(boundary_edges=boundary_edges, version=version))
        files = manifest(self.engine.directory/attempt['id'])
        self.engine.produced(attempt['id'], files, dict(artifact_hash=object_hash(files), hard_pass=False,
            checks=dict(closed_solid=False), evidence=dict(boundary_edges=boundary_edges), media=[]))
        inspection = self.engine.inspect('solid')
        return self.engine.review('solid', inspection['inspection_token'], {'material_structure': False},
            ['synthetic_unknown'], 'Current independent checks remain unacceptable')['issue']

    def test_soft_time_and_counts_do_not_pause(self):
        self.engine.state['started_at'] = time.time()-7200
        self.engine.commit()
        self.engine.ensure_active()
        self.assertEqual(self.engine.state['status'], 'active')
        self.assertIn('wall_seconds', self.engine.state['resource_notices'])
        self.assertIsNone(self.engine.contract['max_known_tokens'])
        snapshot = Controller(self.engine, Backend(self.engine)).snapshot()
        text = json.loads(snapshot[1]['content'][0]['text'])
        self.assertIsNone(text['remaining_wall_seconds'])
        self.assertNotIn('Default budgets:', snapshot[0]['content'])
        json.dumps(text, allow_nan=False)

    def test_partial_improvement_can_continue_beyond_old_two_attempts(self):
        issue = self.produce_failure(200)
        for version, boundaries in enumerate((150, 100, 70, 40), 1):
            issue = self.produce_failure(boundaries, issue, version)
            self.assertEqual(self.engine.state['status'], 'active')
            self.assertFalse(self.engine.state['reviews'][-1]['passed'])
            self.assertTrue(self.engine.state['reviews'][-1]['progress_observed'])
        self.assertEqual(len(self.engine.state['attempts']), 5)

    def test_three_consecutive_nonimprovements_pause_and_persist(self):
        issue = self.produce_failure(200)
        for version in range(1, 4):
            issue = self.produce_failure(200, issue, version)
        self.assertEqual(self.engine.state['status'], 'paused_no_progress')
        reloaded = Supervisor(self.engine.directory, EmptyMemory())
        with self.assertRaisesRegex(ValueError, 'paused'):
            reloaded.ensure_active()

    def test_improvement_resets_only_consecutive_failure_streak(self):
        issue = self.produce_failure(200)
        for version, boundaries in enumerate((200, 150, 150, 150), 1):
            issue = self.produce_failure(boundaries, issue, version)
        self.assertEqual(self.engine.state['status'], 'active')
        self.produce_failure(150, issue, 5)
        self.assertEqual(self.engine.state['status'], 'paused_no_progress')

    def test_regression_cannot_be_claimed_as_progress(self):
        result = independent_progress(dict(checks={'body': True}, evidence={'boundary_edges': 100}),
            dict(checks={'body': False}, evidence={'boundary_edges': 20}), self.contract)
        self.assertFalse(result['observed'])
        self.assertIn('body', result['regressions'])

    def test_retrieval_is_idempotent_but_still_required(self):
        issue = self.produce_failure(200)
        self.engine.retrieve(issue['id'])
        second = self.engine.retrieve(issue['id'])
        self.assertTrue(second['cached'])
        self.assertEqual(len(self.engine.state['retrievals']), 1)
        with self.assertRaisesRegex(ValueError, 'Unchanged or seed-only'):
            self.engine.plan_rework(issue['id'], 'default', None, {}, 'Known material failure diagnosed.',
                ['evidence.boundary_edges'], 'Repeat the identical action without a change.', 'closed_solid')

    def test_repeated_model_decision_reuses_result_then_pauses(self):
        responses = [dict(output=[dict(type='function_call', call_id=str(index), name='execute_stage',
            arguments=json.dumps(dict(stage='invalid', parameters_json='{}', issue_id='')))]) for index in range(3)]
        transport = MagicMock()
        transport.calls = []
        transport.request.side_effect = responses
        controller = Controller(self.engine, Backend(self.engine))
        with patch('transport.Transport', return_value=transport), patch.object(controller, 'execute', wraps=controller.execute) as executor:
            result = controller.live()
        self.assertEqual(executor.call_count, 1)
        self.assertEqual(transport.request.call_count, 3)
        self.assertEqual(result['status'], 'paused_repeated_action')
        with patch('transport.Transport', return_value=transport):
            controller.live(resume=True)
        self.assertEqual(transport.request.call_count, 3)

    def test_different_controller_errors_allow_a_corrected_action(self):
        calls = [dict(type='function_call', call_id=str(index), name='execute_stage',
            arguments=json.dumps(dict(stage='invalid_'+str(index), parameters_json='{}', issue_id=''))) for index in range(3)]
        calls.append(dict(type='function_call', call_id='stop', name='pause_task',
            arguments=json.dumps(dict(reason='A precise missing evidence item requires user clarification.'))))
        transport = MagicMock()
        transport.calls = []
        transport.request.side_effect = [dict(output=[call]) for call in calls]
        with patch('transport.Transport', return_value=transport):
            result = Controller(self.engine, Backend(self.engine)).live()
        self.assertEqual(result['status'], 'paused_needs_evidence')
        self.assertEqual(transport.request.call_count, 4)

    def test_eight_different_stalled_actions_stop(self):
        calls = [dict(type='function_call', call_id=str(index), name='execute_stage',
            arguments=json.dumps(dict(stage='invalid_'+str(index), parameters_json='{}', issue_id=''))) for index in range(8)]
        transport = MagicMock()
        transport.calls = []
        transport.request.side_effect = [dict(output=[call]) for call in calls]
        with patch('transport.Transport', return_value=transport):
            result = Controller(self.engine, Backend(self.engine)).live()
        self.assertEqual(result['status'], 'paused_no_progress')
        self.assertEqual(transport.request.call_count, 8)

    def test_soft_transport_exceeds_threshold_without_reading_credentials(self):
        directory = self.directory/'transport'
        directory.mkdir()
        save(directory/'api_ledger.json', [dict(index=1, status='completed', usage={'total_tokens': 999999})])
        body = dict(status='completed', output=[], model='synthetic', usage=dict(total_tokens=15,
            input_tokens=10, output_tokens=5, input_tokens_details={'cached_tokens': 8}))
        session = MagicMock()
        response = session.post.return_value.__enter__.return_value
        response.status_code = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.iter_lines.return_value = [b'event: response.completed',
            ('data: '+json.dumps(dict(type='response.completed', response=body))).encode(), b'']
        with patch('transport.requests.Session', return_value=session), patch('transport.read_codex_connection', return_value='fake-test-key'):
            Transport(directory, None, None, {'model_requests': 1, 'known_tokens': 160000}).request([], [])
        usage = read(directory/'resource_usage.json')
        self.assertEqual(usage['known_tokens'], 1000014)
        self.assertEqual(usage['reported_cached_input_tokens'], 8)
        self.assertEqual(usage['cached_usage_missing_calls'], 1)
        self.assertIn('known_tokens', usage['warnings'])
        self.assertEqual(session.post.call_count, 1)
        with self.assertRaises(ConnectionFailure):
            Transport(directory, 1, 100).request([], [])

    def test_contract_change_does_not_modify_original(self):
        original = default_contract('unchanged')
        previous = object_hash(original)
        progress_contract(original)
        self.assertEqual(object_hash(original), previous)

    def test_planar_adapter_does_not_import_old_hard_budget_transport(self):
        program = ('from pathlib import Path; import run; '
            'run.backend_type_for({"attachment_type":"planar_seating"}); '
            'import transport; assert Path(transport.__file__).parent == Path.cwd(), transport.__file__')
        process = subprocess.run([sys.executable, '-B', '-c', program],
            cwd=HERE, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)


class CorridorProgressTests(unittest.TestCase):
    def setUp(self):
        self.fixture = GateTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        fixture = self.fixture
        contract = progress_contract(contract_v2(default_contract('Flat contact target')))
        contract['attachment_type'] = 'planar_seating'
        fixture.engine = RepairSupervisor.create(fixture.directory/'progress_run', contract, fixture.memory)

    def test_first_solid_failure_keeps_targeted_repair_corridor_not_acceptance(self):
        fixture = self.fixture
        fixture.to_solid(closed=False)
        result = fixture.review('solid', False)
        self.assertFalse(result['passed'])
        self.assertEqual(fixture.engine.state['status'], 'active')
        self.assertEqual(len(fixture.engine.open_passages()), 1)
        self.assertEqual(fixture.engine.latest('trellis')['status'], 'repair_only')
        with self.assertRaisesRegex(ValueError, 'Upstream'):
            fixture.engine.begin('candidates', 'default', {})
        reloaded = RepairSupervisor(fixture.engine.directory, fixture.memory)
        self.assertEqual(len(reloaded.open_passages()), 1)


if __name__ == '__main__':
    unittest.main()
