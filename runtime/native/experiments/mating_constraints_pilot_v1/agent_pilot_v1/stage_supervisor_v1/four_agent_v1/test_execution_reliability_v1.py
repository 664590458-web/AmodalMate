import copy
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, read, save
from progress_recovery_v1 import ProgressMixin
from reliable_transport_v1 import Transport, RequestUnavailable, RequestBudgetExceeded
import acceptance_timeout_recovery_v1 as recovery
import execution_reliability_v1 as policy
import test_stage_workflow_v1 as workflow_fixtures
import test_authored_acceptance_v1 as acceptance_fixtures


class ProgressState(ProgressMixin):
    def __init__(self):
        self.version = 'geometry_one'
        self.data = dict(stalled_actions=0, no_progress_escalated=False, status='active', pending=None)

    def scope(self):
        return self.version

    def commit(self):
        pass


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.state = ProgressState()

    def step(self, action='read_method', result=None):
        self.state.progress(self.state.scope(), action, result or dict(cached=True))

    def escalate(self):
        for unused in range(8):
            self.step()
        self.assertTrue(self.state.data['no_progress_escalated'])
        self.assertEqual(self.state.data['status'], 'active')

    def test_fresh_preparation_is_bounded_not_experimental_progress(self):
        for index in range(6):
            self.step(result=dict(id=str(index), new_information=True))
        self.assertEqual(self.state.data['stalled_actions'], 0)
        self.assertEqual(self.state.data['reliability_progress']['preparation_used'], 6)
        self.step(result=dict(id='seventh', new_information=True))
        self.assertEqual(self.state.data['stalled_actions'], 1)

    def test_same_read_or_wording_or_invalid_action_not_progress(self):
        self.step(result=dict(id='same', new_information=True))
        self.step(result=dict(id='same', new_information=True))
        self.step('update_task_card', dict(new_information=True))
        self.step('execute_stage', dict(new_information=True, status='rejected_by_controller'))
        self.assertEqual(self.state.data['stalled_actions'], 3)

    def test_global_has_time_to_consult_return_resume_then_execute(self):
        self.escalate()
        self.step('consult_role', dict(status='awaiting_specialist_advice'))
        self.step('read_method', dict(new_information=True, id='help'))
        self.step('return_advice', dict(status='advice_delivered'))
        self.step('resume_specialist', dict(status='specialist_resumed'))
        self.assertEqual(self.state.data['status'], 'active')
        self.state.version = 'new_execution'
        self.state.progress('geometry_one', 'execute_stage', dict(attempt='assembly_001'))
        self.assertEqual(self.state.data['stalled_actions'], 0)
        self.assertFalse(self.state.data['no_progress_escalated'])

    def test_repeated_consultations_cannot_extend_forever(self):
        self.escalate()
        for unused in range(8):
            self.step('consult_role', dict(status='awaiting_specialist_advice'))
        self.assertEqual(self.state.data['status'], 'paused_no_progress')

    def test_nonconsulting_global_stops_after_four_actions(self):
        self.escalate()
        for unused in range(3):
            self.step()
        self.assertEqual(self.state.data['status'], 'active')
        self.step()
        self.assertEqual(self.state.data['status'], 'paused_no_progress')

    def test_existing_approval_pending_is_not_overwritten(self):
        self.state.data['pending'] = dict(kind='region', region='current')
        self.escalate()
        self.assertEqual(self.state.data['pending'], dict(kind='region', region='current'))

    def test_cached_evidence_cannot_reset_and_real_evidence_can(self):
        self.step(result=dict(cached=True, new_evidence=True, new_information=True))
        self.assertEqual(self.state.data['stalled_actions'], 1)
        self.step('diagnose', dict(new_evidence=True))
        self.assertEqual(self.state.data['stalled_actions'], 0)

    def test_explicit_pause_is_preserved(self):
        self.state.data.update(status='paused_needs_evidence', stop_reason='human review')
        self.step()
        self.assertEqual(self.state.data['stop_reason'], 'human review')


class Response:
    def __init__(self, status=200, events=None, headers=None, failure=None):
        self.status_code = status
        self.headers = headers or {'Content-Type': 'text/event-stream' if status == 200 else 'application/json'}
        self.events = events if events is not None else [dict(type='response.completed',
            response=dict(status='completed', output=[dict(type='function_call', name='act_assembly')], usage=dict(total_tokens=13)))]
        self.failure = failure

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, **kwargs):
        yield b'{}'

    def iter_lines(self, **kwargs):
        for event in self.events:
            yield b'data: ' + json.dumps(event).encode()
            yield b''
        if self.failure:
            raise self.failure


def parse(lines):
    pending = None
    for line in lines:
        if line.startswith(b'data:'):
            pending = json.loads(line[5:])
        elif not line and pending:
            if pending['type'] == 'response.completed':
                return pending['response']
            if pending['type'] in ('response.failed', 'response.incomplete', 'error'):
                raise RuntimeError('remote terminal error')
    raise RuntimeError('no completed event')


class TransportTests(unittest.TestCase):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.sent, self.sleeps = [], []

    def transport(self, responses, **options):
        queue = iter(responses)
        sent = self.sent
        class Session:
            def post(self, url, **kwargs):
                sent.append(kwargs['json'])
                response = next(queue)
                if isinstance(response, Exception):
                    raise response
                return response
            def close(self):
                pass
        return Transport(self.directory, session_factory=Session,
            connection_reader=lambda: ('http://local/v1', 'fixture-secret'), parser=options.pop('parser', parse),
            sleep=self.sleeps.append, **options)

    def test_connection_read_and_partial_stream_failures_retry_before_dispatch(self):
        transport = self.transport([ConnectionError('private-error'), Response(events=[], failure=TimeoutError()),
            Response(events=[dict(type='response.function_call_arguments.delta', delta='partial')]), Response()])
        result = transport.request([], [])
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(self.sent), 4)
        self.assertTrue(all(payload == self.sent[0] for payload in self.sent))
        self.assertEqual(self.sleeps, [2, 5, 10])
        self.assertEqual(len(list(self.directory.glob('response_*.json'))), 1)
        self.assertTrue(all(row['tool_executed'] is False for row in transport.calls[:-1]))
        self.assertNotIn('private-error', (self.directory / 'api_ledger.json').read_text())
        self.assertNotIn('fixture-secret', (self.directory / 'api_ledger.json').read_text())

    def test_retryable_http_status_and_retry_after(self):
        transport = self.transport([Response(429, headers={'Retry-After': '999'}), Response(408), Response(502), Response()])
        transport.request([], [])
        self.assertEqual(self.sleeps, [30, 5, 10])

    def test_no_retry_for_auth_certificate_or_terminal_model_error(self):
        for response in [Response(401), Response(403), Response(400), ssl.SSLCertVerificationError(),
                Response(events=[dict(type='response.incomplete')]), Response(events=[dict(type='response.failed')])]:
            with self.subTest(response=response):
                before = len(self.sent)
                transport = self.transport([response])
                with self.assertRaises(RequestUnavailable):
                    transport.request([], [])
                self.assertEqual(len(self.sent) - before, 1)

    def test_all_retries_count_and_exhaustion_is_bounded(self):
        transport = self.transport([TimeoutError()] * 4)
        with self.assertRaises(RequestUnavailable):
            transport.request([], [])
        self.assertEqual(len(transport.calls), 4)
        self.assertEqual(read(self.directory / 'resource_usage.json')['model_requests'], 4)
        self.assertTrue(transport.calls[-1]['retry_exhausted'])

    def test_budget_is_checked_before_each_retry(self):
        transport = self.transport([Response(503), Response()], budget_guard=lambda: len(self.sent) >= 1)
        with self.assertRaises(RequestBudgetExceeded):
            transport.request([], [])
        self.assertEqual(len(self.sent), 1)

    def test_complete_response_never_retried(self):
        transport = self.transport([Response()], max_requests=1)
        transport.request([], [])
        self.assertEqual(len(self.sent), 1)
        with self.assertRaises(RequestBudgetExceeded):
            transport.request([], [])

    def test_stream_bound_and_malformed_event_are_not_retryable(self):
        for lines in ([b'data: bad-json', b''], [b'x' * (2 * 1024 ** 2 + 1)]):
            response = Response()
            response.iter_lines = lambda **kwargs: iter(lines)
            before = len(self.sent)
            with self.assertRaises(RequestUnavailable):
                self.transport([response]).request([], [])
            self.assertEqual(len(self.sent) - before, 1)


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / 'attempts/assembly_000/workspace/cases/fixture'
        for name in ('outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json',
                     'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'bound-source')
        self.inputs = self.directory / 'measurements/input'
        save(self.inputs / 'request.json', dict(cases=[]))
        self.spec = {}
        self.code = 'print("fixture")'
        self.calls = []

    def runner(self, results):
        sequence = iter(results)
        def execute(code, inputs, directory, seconds, budget_limited):
            self.calls.append(dict(seconds=seconds, code=code, inputs=inputs, budget_limited=budget_limited))
            record = next(sequence)
            save(directory / 'work/measurements.json', dict(measurements=['good' if record == 'executed' else 'partial']))
            return dict(status='executed' if record == 'executed' else 'resource_limit' if record in ('wall_timeout', 'output_limit', 'run_budget') else record,
                limit_kind=None if record == 'executed' else record, seconds=seconds, requested_seconds=seconds,
                code_sha256=hashlib.sha256(code.encode()).hexdigest())
        return recovery.Runner(self.directory, self.spec, lambda: self.root, execute)

    def test_timeout_retries_same_code_input_and_discards_partial_output(self):
        runner = self.runner(['wall_timeout', 'executed', 'executed'])
        result = runner(self.code, self.inputs, self.directory / 'first')
        self.assertEqual(result, dict(measurements=['good']))
        self.assertEqual([row['seconds'] for row in self.calls], [90, 180])
        runner(self.code, self.inputs, self.directory / 'next_blind_batch')
        self.assertEqual(self.calls[-1]['seconds'], 180)
        self.assertEqual(self.calls[0]['code'], self.calls[1]['code'])
        self.assertEqual(self.calls[0]['inputs'], self.calls[1]['inputs'])
        self.assertEqual(read(self.directory / 'first/attempt_0/work/measurements.json')['measurements'], ['partial'])

    def test_exhausted_binding_cannot_get_another_automatic_retry(self):
        runner = self.runner(['wall_timeout'] * 3)
        with self.assertRaises(recovery.AcceptanceExecutionTimeout):
            runner(self.code, self.inputs, self.directory / 'first')
        with self.assertRaises(recovery.AcceptanceExecutionTimeout):
            runner(self.code, self.inputs, self.directory / 'second')
        self.assertEqual(len(self.calls), 3)

    def test_script_output_and_budget_errors_not_retried(self):
        for index, outcome in enumerate(('script_failed', 'output_limit', 'invalid_artifact', 'run_budget')):
            runner = self.runner([outcome])
            before = len(self.calls)
            with self.subTest(outcome=outcome), self.assertRaises((ValueError, recovery.AcceptanceBudgetExceeded)):
                runner(self.code + str(index), self.inputs, self.directory / ('failure_' + str(index)))
            self.assertEqual(len(self.calls) - before, 1)

    def test_remaining_run_budget_caps_the_sandbox(self):
        self.spec['resource_limits'] = dict(elapsed_seconds=20)
        save(self.directory / 'state.json', dict(transactions=[dict(started_at=time.time() - 10)]))
        runner = self.runner(['run_budget'])
        with self.assertRaises(recovery.AcceptanceBudgetExceeded):
            runner(self.code, self.inputs, self.directory / 'budget')
        self.assertLessEqual(self.calls[0]['seconds'], 10)
        self.assertTrue(self.calls[0]['budget_limited'])

    def test_exhausted_budget_prevents_even_first_execution(self):
        self.spec['resource_limits'] = dict(elapsed_seconds=1)
        save(self.directory / 'state.json', dict(transactions=[dict(started_at=time.time() - 10)]))
        with self.assertRaises(recovery.AcceptanceBudgetExceeded):
            self.runner([])(self.code, self.inputs, self.directory / 'budget')
        self.assertFalse(self.calls)

    def test_input_change_or_wrong_executed_code_cannot_be_accepted(self):
        def mutate(code, inputs, directory, seconds, budget_limited):
            save(inputs / 'request.json', dict(changed=True))
            return dict(status='executed', code_sha256=hashlib.sha256(code.encode()).hexdigest())
        runner = recovery.Runner(self.directory, {}, lambda: self.root, mutate)
        with self.assertRaisesRegex(ValueError, 'binding changed'):
            runner(self.code, self.inputs, self.directory / 'mutate')
        runner.execute = lambda *args: dict(status='executed', code_sha256='wrong')
        with self.assertRaisesRegex(ValueError, 'registered code'):
            runner(self.code, self.inputs, self.directory / 'wrong')

    def test_real_sandbox_timeout_and_fresh_execution(self):
        code = 'import time,json\ntime.sleep(.35)\nopen("/work/measurements.json","w").write(json.dumps({"measurements": []}))\n'
        first = recovery.execute_once(code, self.inputs, self.directory / 'real_timeout', .05)
        self.assertEqual(first['limit_kind'], 'wall_timeout')
        second = recovery.execute_once(code, self.inputs, self.directory / 'real_completed', 5)
        self.assertEqual(second['status'], 'executed', second)
        self.assertFalse(second['geometry_acceptance'])

    def test_failed_measurement_is_not_retried_by_recovery_scope(self):
        import authored_acceptance_executor_v1 as executor
        import acceptance_reuse_compute_v1 as reuse
        original_evaluate, original_preflight = executor.evaluate, reuse.preflight
        with patch.object(executor, 'evaluate', return_value=dict(passed=False)) as evaluate:
            with recovery.acceptance_scope(self.directory, {}, lambda: self.root):
                result = executor.evaluate('code', {}, None, None, {}, self.directory)
            self.assertFalse(result['passed'])
            self.assertEqual(evaluate.call_count, 1)
            self.assertIsInstance(evaluate.call_args.kwargs['runner'], recovery.Runner)
        self.assertIs(executor.evaluate, original_evaluate)
        self.assertIs(reuse.preflight, original_preflight)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        import test_roundoff_review_v1 as fixtures
        fixtures.PolicyTests.setUp(self)

    def enable(self):
        shutil.rmtree(self.directory / 'memory')
        shutil.copytree(self.master, self.directory / 'memory')
        policy.initialize_reliability(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def test_new_entry_inherits_roundoff_memory_and_original_thresholds(self):
        original = copy.deepcopy(self.state.spec['numerical'])
        self.enable()
        self.assertEqual(self.state.spec['numerical'], original)
        self.assertTrue(self.state.spec['method_memory_v1']['method_only'])
        self.assertTrue(self.state.spec['roundoff_review_v1'])
        self.assertTrue(self.state.spec['trellis_shape_review_v1'])
        self.assertIsInstance(self.state, ProgressMixin)
        self.assertIsInstance(self.controller.backend, policy.Backend)
        for name, checksum in read(self.directory / 'release.json')['files'].items():
            self.assertEqual(digest(name), checksum)

    def test_old_run_rejected_without_upgrade(self):
        before = digest(self.directory / 'state.json')
        with self.assertRaisesRegex(ValueError, 'new run'):
            policy.Controller(self.directory)
        self.assertEqual(before, digest(self.directory / 'state.json'))

    def test_started_run_cannot_be_reinitialized(self):
        self.state.data['transactions'] = [dict(id=0)]
        self.state.commit()
        before = {name: digest(self.directory / name) for name in ('spec.json', 'state.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'historical'):
            policy.initialize_reliability(lambda: self.directory)
        self.assertEqual(before, {name: digest(self.directory / name) for name in before})

    def test_live_only_substitutes_transport_and_restores_loader(self):
        import runtime
        self.enable()
        original = runtime.load
        def live(instance):
            self.assertIs(runtime.load('bounded', HERE / 'agent_transport_v1.py').Transport, Transport)
            return 'test_only'
        with patch.object(policy.RoundoffController, 'live', live):
            self.assertEqual(self.controller.live(), 'test_only')
        self.assertIs(runtime.load, original)

    def test_transport_failure_never_becomes_geometry_failure(self):
        self.enable()
        with patch.object(policy.RoundoffController, 'live', side_effect=RequestUnavailable('fixture')):
            with self.assertRaises(RequestUnavailable):
                self.controller.live()
        self.assertEqual(self.state.data['status'], 'paused_external_service')
        self.assertFalse(self.state.data['execution_failure']['geometry_failure'])
        self.assertFalse(self.state.data['attempts'])

    def test_foreground_uses_new_controller(self):
        with patch.object(sys, 'path', list(sys.path)):
            from ops.confirmed_execution_reliability_v1 import LiveController
        self.assertTrue(issubclass(LiveController, policy.Controller))

    def test_assembly_worker_job_is_bound_and_other_workers_untouched(self):
        self.enable()
        root = self.directory / 'attempts/assembly_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        job = self.directory / 'fixture_job.json'
        save(job, dict(stage='assembly'))
        import acceptance_reuse_v1 as reuse
        original_subprocess = reuse.subprocess.run
        def delegated(instance, root, settings, name):
            return reuse.subprocess.run(['python', '-B', str(HERE / 'acceptance_reuse_worker_v1.py'), '--job', str(job)])
        with patch.object(policy.RoundoffBackend, 'run_worker', delegated), patch.object(reuse.subprocess, 'run', return_value=7) as launch:
            self.assertEqual(self.controller.backend.run_worker(root, dict(stage='assembly')), 7)
            self.assertEqual(Path(launch.call_args.args[0][2]).name, 'reliability_worker_v1.py')
            self.assertEqual(read(job)[policy.POLICY], policy.policy_binding())
        self.assertIs(reuse.subprocess.run, original_subprocess)


class FullPipelineTests(workflow_fixtures.WorkflowFixture):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        outer = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(outer.cleanup)
        master = Path(outer.name) / 'master'
        import method_memory_v1
        from method_memory_store_v1 import MethodLibrary
        from common import ROLES, object_hash
        MethodLibrary(master).initialize()
        for role in ROLES:
            save(master / role / 'catalog.json', dict(methods=[]))
        master_patch = patch.object(method_memory_v1, 'MASTER', master)
        master_patch.start()
        self.addCleanup(master_patch.stop)
        def initialize(initializer):
            def fresh():
                directory = Path(initializer())
                shutil.rmtree(directory / 'memory')
                shutil.copytree(master, directory / 'memory')
                spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
                spec['numerical'] = dict(length_tolerance_mm=.001, full_B_collision_mm3=1e-6)
                state['spec_hash'] = object_hash(spec)
                save(directory / 'spec.json', spec)
                save(directory / 'state.json', state)
                return directory
            return policy.initialize_reliability(fresh)
        with patch.object(acceptance_fixtures.policy, 'initialize_authored', initialize):
            acceptance_fixtures.IntegrationTests.setUp(self)
        self.controller = policy.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    register = acceptance_fixtures.IntegrationTests.register
    acceptance_review = acceptance_fixtures.IntegrationTests.acceptance_review

    def test_recovered_acceptance_still_needs_two_frames_controls_and_global_review(self):
        self.seed()
        self.register()
        original_initializer = recovery.Runner.__init__
        executions = []
        def initialize_runner(instance, *args, **kwargs):
            original_initializer(instance, *args, **kwargs)
            real_execute = instance.execute
            def inject(code, inputs, directory, seconds, limited=False):
                executions.append(seconds)
                if len(executions) == 1:
                    save(directory / 'execution.json', dict(status='resource_limit'))
                    return dict(status='resource_limit', limit_kind='wall_timeout', seconds=90,
                        requested_seconds=seconds, code_sha256=hashlib.sha256(code.encode()).hexdigest())
                return real_execute(code, inputs, directory, seconds, limited)
            instance.execute = inject
        with patch.object(recovery.Runner, '__init__', initialize_runner):
            result = self.assembly()
        self.assertTrue(result['hard_pass'], result)
        self.assertEqual(executions, [90, 180, 180])
        attempt = self.state.latest('assembly')
        root = self.backend.root(attempt)
        report = read(root / acceptance_fixtures.policy.REPORT)
        self.assertEqual(report['execution_count'], 2)
        self.assertTrue(report['deterministic_and_frame_invariant'])
        self.assertTrue(all(report['targeted_controls'].values()))
        self.assertEqual(digest(root / 'outputs/solid_repair_final/raw.npz'),
            digest(root / 'outputs/stage_repair/repaired.npz'))
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        with self.assertRaisesRegex(ValueError, 'explicitly review'):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True,
                reason='Static fit only.', version_choice='prefer_current'))
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Actual synthetic relation and controls reviewed.', version_choice='prefer_current',
            acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertFalse(any(row.get('case_ids') for row in self.state.data.get('experiences', [])))

    def test_collision_cannot_be_recovered_as_timeout(self):
        acceptance_fixtures.IntegrationTests.test_old_collision_failure_cannot_be_overridden(self)

    def test_constant_pass_validator_still_fails_negative_controls(self):
        self.seed()
        code = acceptance_fixtures.BOX_CODE.replace(
            "float(np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0)))", '2.0')
        self.register(code=code)
        result = self.assembly()
        self.assertFalse(result['hard_pass'])
        report = read(self.backend.root(self.state.latest('assembly')) / acceptance_fixtures.policy.REPORT)
        self.assertTrue(report['current_and_exported_pass'])
        self.assertFalse(report['passed'])
        self.assertFalse(all(report['targeted_controls'].values()))

    def test_real_live_loop_dispatches_only_completed_response_once(self):
        self.seed()
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', reason='Synthetic controller test')
        self.state.commit()
        decision = dict(action='pause_task', arguments_json=json.dumps(dict(reason='Synthetic stop after dispatch verification')))
        complete = Response(events=[dict(type='response.completed', response=dict(status='completed',
            output=[dict(type='function_call', name='act_global', arguments=json.dumps(decision))],
            usage=dict(total_tokens=13)))])
        responses = iter([Response(events=[dict(type='response.function_call_arguments.delta', delta='partial')]), complete])
        sent = []
        class Session:
            def post(self, url, **kwargs):
                sent.append(kwargs['json'])
                return next(responses)
            def close(self):
                pass
        def factory(*args, **kwargs):
            kwargs.update(session_factory=Session, connection_reader=lambda: ('http://fixture/v1', 'fixture'),
                parser=parse, sleep=lambda seconds: None)
            return Transport(*args, **kwargs)
        with patch.object(policy.reliable_transport_v1, 'Transport', factory), \
                patch.object(self.controller, 'execute', wraps=self.controller.execute) as execute:
            self.assertEqual(self.controller.live(), 'paused_needs_evidence')
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(execute.call_args.args[:2], ('global', 'pause_task'))
        self.assertEqual(len(sent), 2)
        self.assertEqual(len(self.state.data['transactions']), 1)
        self.assertEqual(self.state.data['transactions'][0]['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
