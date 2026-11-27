from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from common import CPU, HERE, ROLES, STAGES, digest, manifest, object_hash, read, save
from state import State
from progress_recovery_v1 import ProgressMixin
import unattended_policy_v1 as policy
import unattended_controller_v1 as controller_module
import unattended_execution_v1 as execution
import unattended_scheduler_v1 as scheduler
from unattended_measurements_v1 import vector_angle_degrees, plane_separation, paired_distances


LIMITS = dict(model_requests=40, reported_tokens=1000000, elapsed_seconds=300, mm_attempts=2, trellis_attempts=2)


def minimal(directory, values=None):
    spec = dict(case_id='fixture', resource_limits=LIMITS, **{policy.POLICY: policy.binding(values)})
    save(directory / 'spec.json', spec)
    data = dict(status='active', spec_hash=object_hash(spec), current={stage: None for stage in STAGES},
        attempts=[], diagnostics=[], events=[], transactions=[], pending=None, repeated={}, experiences=[],
        histories={role: [] for role in ROLES}, stalled_actions=0, no_progress_escalated=False)
    save(directory / 'state.json', data)
    save(directory / 'release.json', dict(files={}, role_catalogs={}))
    return directory


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = minimal(self.root / 'run')


class NumericTests(unittest.TestCase):
    def test_angles_stable_at_parallel_opposed_and_nearly_parallel(self):
        self.assertEqual(vector_angle_degrees([1, 0, 0], [-1, 0, 0]), 180.)
        self.assertEqual(vector_angle_degrees([1, 0, 0], [-1, 0, 0], unoriented=True), 0.)
        self.assertLess(vector_angle_degrees([1, 0, 0], [1, 1e-12, 0]), 1e-9)
        self.assertEqual(vector_angle_degrees([1e300, 0, 0], [0, 1e-300, 0]), 90.)

    def test_joint_rigid_frame_invariance_and_wrong_pairing(self):
        first = np.array([[0., 0., 0.], [1., 0., 0.]])
        second = first + [0., 2., 0.]
        random = np.random.default_rng(42)
        for unused in range(30):
            rotation, unused_basis = np.linalg.qr(random.normal(size=(3, 3)))
            translation = random.normal(size=3) * 10
            np.testing.assert_allclose(paired_distances(first @ rotation + translation,
                second @ rotation + translation), [2., 2.], atol=1e-12)
            self.assertAlmostEqual(plane_separation(first[0] @ rotation + translation,
                second[0] @ rotation + translation, np.array([0., 1., 0.]) @ rotation), 2.)
        self.assertGreater(paired_distances(first, second[::-1]).max(), 2.)

    def test_invalid_vectors_and_missing_pairing_rejected(self):
        for value in ([0, 0, 0], [float('nan'), 0, 0], [1, 2]):
            with self.assertRaises(ValueError):
                vector_angle_degrees(value, [1, 0, 0])
        with self.assertRaises(ValueError):
            paired_distances([[0, 0, 0]], [[0, 0, 0], [1, 0, 0]])

    def test_real_blind_acceptance_with_library_keeps_negative_controls(self):
        import test_authored_acceptance_v1 as fixture
        from unattended_worker_v1 import measurement_scope
        test = fixture.SandboxTests()
        test.setUp()
        self.addCleanup(test.doCleanups)
        code = fixture.BOX_CODE.replace('import numpy as np',
            'import numpy as np\nimport sys\nsys.path.insert(0,"/input")\nfrom v1_measurements import paired_distances')
        code = code.replace("np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0))",
            "paired_distances([moving['vertices'].mean(axis=0)], [fixed['vertices'].mean(axis=0)])[0]")
        with measurement_scope():
            result = test.evaluate(code)
        self.assertTrue(result['passed'], result)
        self.assertTrue(result['deterministic_and_frame_invariant'])


class PolicyTests(Fixture):
    def test_nonpositive_or_unbounded_recovery_rejected(self):
        for values in ({'worker_seconds': 0}, {'request_resumes': 999}, {'unknown': 1}, {'heartbeat_seconds': True}):
            with self.assertRaises(ValueError):
                policy.settings(values)

    def test_old_run_and_changed_release_policy_rejected(self):
        spec = read(self.run / 'spec.json')
        spec.pop(policy.POLICY)
        save(self.run / 'spec.json', spec)
        with self.assertRaises(ValueError):
            policy.verify_binding(self.run)

    def test_shared_faults_are_distinct_from_geometry_and_local_faults(self):
        self.assertEqual(policy.classify(OSError(errno.ENOSPC, 'full'))['scope'], 'batch')
        self.assertEqual(policy.classify(ledger={'http_status': 401})['scope'], 'batch')
        self.assertEqual(policy.classify(SyntaxError('bad code'))['category'], 'program_error')
        self.assertEqual(policy.classify(state={'status': 'paused_needs_evidence'})['category'], 'unresolved_geometry')
        self.assertFalse(policy.classify(state={'status': 'cancelled_by_user'})['retryable'])
        self.assertTrue(policy.classify(ledger=dict(tool_executed=False,
            error_category='transient_request_or_truncated_stream'))['retryable'])
        self.assertFalse(policy.classify(state={'status': 'paused_resource_budget'}, ledger=dict(tool_executed=False,
            error_category='transient_request_or_truncated_stream'))['retryable'])


class TestState(ProgressMixin, State):
    pass


class DummyController(controller_module.ManagedMixin):
    def __init__(self, directory):
        self.state = TestState(directory)
        self.journal = directory / 'unattended/decision.json'
        self.calls = []
        self.usage = Mock()

    def execute(self, role, action, arguments):
        self.calls.append((role, action, arguments))
        self.state.data['events'].append(dict(action=action))
        if action == 'pause_task':
            self.state.data.update(status='paused_needs_evidence', stop_reason='Synthetic unresolved geometry')
        return dict(status='executed', new_evidence=True)

    def snapshot(self, role):
        return []

    def finalize(self):
        return self.state.data['status']


class CheckpointTests(Fixture):
    def setUp(self):
        super().setUp()
        self.controller = DummyController(self.run)

    def transaction(self):
        row = dict(id=0, role='mm', status='reserved', started_at=time.time())
        self.controller.state.data['transactions'].append(row)
        self.controller.state.commit()
        return row

    def decision(self):
        return self.controller.checkpoint('decided', transaction=0, action='diagnose',
            arguments={'code': 'print("synthetic diagnostic")'}, before=self.controller.state.scope())

    def test_completed_action_after_crash_finalized_without_reexecution(self):
        transaction, record = self.transaction(), self.decision()
        with patch.object(self.controller, 'finish', side_effect=RuntimeError('injected after tool result')):
            with self.assertRaises(RuntimeError):
                self.controller.dispatch(transaction, record)
        restarted = DummyController(self.run)
        restarted.recover()
        self.assertEqual(restarted.calls, [])
        self.assertEqual(len(restarted.state.data['events']), 1)
        self.assertEqual(restarted.state.data['transactions'][0]['status'], 'completed')
        self.assertEqual(len(restarted.state.data['histories']['mm']), 1)
        restarted.recover()
        self.assertEqual(len(restarted.state.data['histories']['mm']), 1)

    def test_saved_decision_does_not_require_another_request(self):
        self.transaction()
        self.decision()
        restarted = DummyController(self.run)
        saved = restarted.recover()
        restarted.dispatch(restarted.state.data['transactions'][-1], saved)
        self.assertEqual(len(restarted.calls), 1)

    def test_request_without_dispatched_tool_can_resume(self):
        self.transaction()
        self.controller.checkpoint('requesting', transaction=0)
        restarted = DummyController(self.run)
        restarted.recover()
        self.assertEqual(restarted.state.data['transactions'][0]['status'], 'failed')
        self.assertFalse(restarted.calls)

    def test_uncertain_tool_never_blindly_replayed(self):
        transaction = self.transaction()
        transaction['status'] = 'started'
        self.controller.state.commit()
        self.controller.checkpoint('executing', transaction=0)
        with self.assertRaisesRegex(RuntimeError, 'no automatic replay'):
            DummyController(self.run).recover()

    def test_changed_state_invalidates_completed_action_receipt(self):
        transaction, record = self.transaction(), self.decision()
        with patch.object(self.controller, 'finish', side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.controller.dispatch(transaction, record)
        state = read(self.run / 'state.json')
        state['events'].append({'tampered': True})
        save(self.run / 'state.json', state)
        with self.assertRaises(RuntimeError):
            DummyController(self.run).recover()

    def test_request_recovery_is_bounded_without_resetting_usage(self):
        self.controller.state.data.update(status='paused_external_service')
        self.controller.state.data['transactions'] = [dict(id=0, role='mm', status='failed', started_at=time.time())]
        self.controller.state.commit()
        ledger = [dict(tool_executed=False, error_category='transient_request_or_truncated_stream', usage={'total_tokens': 123})]
        save(self.run / 'agents/mm/api_ledger.json', ledger)
        self.assertTrue(self.controller.prepare_resume())
        self.controller.state.data['status'] = 'paused_external_service'
        self.assertFalse(self.controller.prepare_resume())
        self.assertEqual(read(self.run / 'agents/mm/api_ledger.json'), ledger)
        self.assertEqual(self.controller.state.spec['resource_limits'], LIMITS)

    def test_live_loop_uses_role_decision_and_rejects_malformed_calls(self):
        decision = dict(output=[dict(type='function_call', name='act_mm', arguments=json.dumps(
            dict(action='pause_task', arguments_json=json.dumps({'reason': 'Cannot prove synthetic geometry'}))))])
        sender = Mock(request=Mock(side_effect=[dict(output=[]), decision]))
        with patch.object(controller_module, 'verify_run'), patch.object(self.controller, 'transports', return_value={'mm': sender}), \
                patch.object(controller_module.previous, 'compact_copies'):
            result = self.controller.live()
        self.assertEqual(result, 'paused_needs_evidence')
        self.assertEqual(len(self.controller.calls), 1)
        self.assertEqual(self.controller.state.data['transactions'][0]['action'], 'malformed_decision')

    def test_finalization_keeps_method_only_export_bridge(self):
        import artifact_retention_v1 as retention
        import method_memory_v1 as methods
        self.controller.state.data['status'] = 'complete'
        self.controller.state.spec['key_delivery_v1'] = {'keep_debug': False}
        self.controller.certify_experience = Mock()
        self.controller.publish_experience = Mock()
        original = retention.export_library

        def compact(directory, **kwargs):
            self.assertIs(retention.export_library, methods.export_library)
            self.assertEqual(directory, self.run)
            self.assertTrue(kwargs['already_locked'])

        with patch.object(retention, 'compact', side_effect=compact):
            self.assertEqual(controller_module.ManagedMixin.finalize(self.controller), 'complete')
        self.assertIs(retention.export_library, original)


class WorkerTests(Fixture):
    def job(self, stage='assembly', phase='inspect', program='import time; time.sleep(10)'):
        root = self.run / 'attempts/assembly_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        delegate = self.root / 'synthetic_worker.py'
        delegate.write_text(program)
        job = root.parents[2] / 'inspection_job.json'
        save(job, dict(root=str(root), stage=stage, phase=phase, operation='novel'))
        return root, job, delegate

    def test_actual_timeout_stops_only_owned_worker_and_records_no_verdict(self):
        root, job, delegate = self.job()
        executor = execution.WorkerExecutor(self.run)
        executor.limits['inspection_seconds'] = 1
        command = [CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(job)]
        original_popen = subprocess.Popen
        captured = []

        def start(command, **kwargs):
            child = original_popen([CPU, '-B', str(delegate)], **kwargs)
            captured.append(child)
            return child

        with patch.object(execution.subprocess, 'Popen', side_effect=start):
            result = executor(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 124)
        self.assertIsNotNone(captured[0].poll())
        self.assertEqual(read(root / 'execution_fault.json')['geometry_verdict'], 'not_established')
        self.assertEqual(read(root / 'execution_fault.json')['category'], 'worker_timeout')
        with self.assertRaisesRegex(RuntimeError, 'already dispatched'):
            executor(command)

    def test_pre_dispatch_launch_failure_retries_once_without_replaying_work(self):
        root, job, delegate = self.job(program='pass')
        save(root / 'inspection/receipt.json', {'hard_pass': False})
        executor = execution.WorkerExecutor(self.run)
        original_popen = subprocess.Popen
        calls = []

        def start(command, **kwargs):
            calls.append(command)
            if len(calls) == 1:
                raise OSError(errno.EAGAIN, 'temporary process limit')
            return original_popen([CPU, '-B', str(delegate)], **kwargs)

        with patch.object(execution.subprocess, 'Popen', side_effect=start):
            result = executor([CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(job)])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(calls), 2)

    def test_output_contract_checks_delivery_not_geometric_pass(self):
        root, job, delegate = self.job(program='pass')
        with self.assertRaisesRegex(ValueError, 'required regular output'):
            execution.output_receipts(root, read(job))
        save(root / 'inspection/receipt.json', {'hard_pass': False})
        self.assertIn('inspection/receipt.json', execution.output_receipts(root, read(job)))
        save(root / 'inspection/receipt.json', {'hard_pass': 'yes'})
        with self.assertRaisesRegex(ValueError, 'phase contract'):
            execution.output_receipts(root, read(job))

    def test_stale_pid_identity_does_not_match(self):
        identity = execution.process_identity(os.getpid())
        self.assertTrue(execution.same_process(identity))
        self.assertFalse(execution.same_process(dict(identity, ticks='invalid')))

    def test_actual_memory_guard_reports_computation_not_shape_failure(self):
        root, job, delegate = self.job()
        executor = execution.WorkerExecutor(self.run)
        original_popen = subprocess.Popen
        with patch.object(execution.subprocess, 'Popen', side_effect=lambda command, **kwargs:
                original_popen([CPU, '-B', str(delegate)], **kwargs)), \
                patch.object(execution, 'process_tree', return_value={'rss_bytes': 40 * 1024**3, 'processes': 1}):
            result = executor([CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(job)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 124)
        self.assertEqual(read(root / 'execution_fault.json')['category'], 'worker_memory')
        self.assertEqual(read(root / 'execution_fault.json')['geometry_verdict'], 'not_established')

    def test_completed_resident_receipt_recovers_lost_reply_not_geometry_acceptance(self):
        root, job, delegate = self.job(stage='mm', phase='execute', program='raise SystemExit(1)')
        payload = read(job)
        payload['operation'] = 'default'
        save(job, payload)
        original_popen = subprocess.Popen

        def start(command, **kwargs):
            save(root / 'worker_result.json', dict(completed=True, resident={'generation_number': 1}))
            return original_popen([CPU, '-B', str(delegate)], **kwargs)

        with patch.object(execution.subprocess, 'Popen', side_effect=start):
            result = execution.WorkerExecutor(self.run)([CPU, '-B', str(HERE / 'serial_resident_v1.py'),
                '--job', str(job), '--endpoint', '/unused'])
        self.assertEqual(result.returncode, 0)
        record = read(next((self.run / 'unattended/workers').glob('*.json')))
        self.assertTrue(record['independent_inspection_pending'])
        self.assertEqual(record['geometry_verdict'], 'not_established')


class SchedulerTests(Fixture):
    def setUp(self):
        super().setUp()
        self.batch = self.root / 'batch'
        self.rows = [dict(run_name='fixture_%d_v1' % index, status='pending', launches=0, resumes=0) for index in range(3)]
        self.plan = dict(execution=policy.settings({'cooldown_seconds': 1}), resource_limits=LIMITS)
        save(self.batch / 'queue.json', dict(status='prepared', current=None, cases=self.rows))
        self.addCleanup(patch.stopall)
        patch.object(scheduler, 'verify_plan', return_value=self.plan).start()
        patch.object(scheduler, 'HERE', self.root).start()
        patch.object(scheduler.shutil, 'disk_usage', return_value=SimpleNamespace(free=200 * 1024**3)).start()
        self.results = {}
        patch.object(scheduler, 'outcome', side_effect=lambda path: self.results[Path(path).name]).start()

    def result(self, name, status='complete', category='complete', retryable=False, scope='case'):
        minimal(self.root / 'runs' / name)
        self.results[name] = dict(status=status, completion=status == 'complete', category=category,
            retryable=retryable, scope=scope, geometry_verdict='accepted' if status == 'complete' else 'not_established')

    def run_queue(self, execute):
        return scheduler.run_batch(self.batch, execute=execute, health=lambda: {'ready': True})

    def test_missing_result_and_single_case_error_do_not_stop_later_cases(self):
        called = []

        def execute(batch, row, plan):
            called.append(row['run_name'])
            if len(called) == 1:
                raise FileNotFoundError('Historic result summary does not exist')
            self.result(row['run_name'])
            return {'exit_code': 0}

        queue = self.run_queue(execute)
        self.assertEqual(len(called), 3)
        self.assertEqual(queue['status'], 'finished')
        self.assertEqual([row['status'] for row in queue['cases']], ['execution_failed', 'complete', 'complete'])

    def test_transient_request_deferred_to_tail_without_blocking_other_cases(self):
        called = []

        def execute(batch, row, plan):
            called.append(row['run_name'])
            if len(called) == 1:
                self.result(row['run_name'], 'execution_failed', 'transient_request', True)
            else:
                self.result(row['run_name'])
            return {'exit_code': 0}

        queue = self.run_queue(execute)
        self.assertEqual(called, ['fixture_0_v1', 'fixture_1_v1', 'fixture_2_v1', 'fixture_0_v1'])
        self.assertTrue(all(row['status'] == 'complete' for row in queue['cases']))

    def test_completed_rows_never_replayed_after_scheduler_restart(self):
        for row in self.rows:
            self.result(row['run_name'])
        execute = Mock()
        queue = self.run_queue(execute)
        execute.assert_not_called()
        self.assertEqual(queue['status'], 'finished')

    def test_shared_storage_failure_pauses_without_losing_pending_rows(self):
        queue = self.run_queue(Mock(side_effect=OSError(errno.ENOSPC, 'shared disk full')))
        self.assertEqual(queue['status'], 'paused_shared_resource')
        self.assertEqual([row['status'] for row in queue['cases']], ['pending'] * 3)

    def test_shared_auth_failure_stops_batch_not_geometry(self):
        def execute(batch, row, plan):
            self.result(row['run_name'], 'execution_failed', 'shared_authentication', scope='batch')
            return {}
        queue = self.run_queue(execute)
        self.assertEqual(queue['status'], 'paused_shared_resource')
        self.assertEqual(queue['cases'][0]['result']['geometry_verdict'], 'not_established')

    def test_user_cancelled_case_is_not_run_or_counted_as_complete(self):
        self.result('fixture_0_v1', 'cancelled', 'user_cancelled')
        called = []

        def execute(batch, row, plan):
            called.append(row['run_name'])
            self.result(row['run_name'])
            return {}
        queue = self.run_queue(execute)
        self.assertNotIn('fixture_0_v1', called)
        self.assertEqual(queue['cases'][0]['status'], 'cancelled')
        self.assertEqual(read(self.batch / 'progress.json')['complete'], 2)

    def test_repeated_transient_failure_exhausts_only_its_own_recovery(self):
        called = []

        def execute(batch, row, plan):
            called.append(row['run_name'])
            if row['run_name'] == 'fixture_0_v1':
                self.result(row['run_name'], 'execution_failed', 'transient_request', True)
            else:
                self.result(row['run_name'])
            return {}
        queue = self.run_queue(execute)
        self.assertEqual(called.count('fixture_0_v1'), 2)
        self.assertEqual(queue['status'], 'finished')
        self.assertEqual(read(self.batch / 'progress.json')['complete'], 2)

    def test_seven_case_fault_injection_finishes_queue_without_manual_result_file(self):
        rows = [dict(run_name='synthetic_%d_v1' % index, status='pending', launches=0, resumes=0) for index in range(7)]
        save(self.batch / 'queue.json', dict(status='prepared', current=None, cases=rows))
        called = []

        def execute(batch, row, plan):
            called.append(row['run_name'])
            if len(called) == 1:
                self.result(row['run_name'], 'execution_failed', 'transient_request', True)
            else:
                self.result(row['run_name'])
            return {}
        queue = self.run_queue(execute)
        self.assertEqual(len(called), 8)
        self.assertEqual(queue['status'], 'finished')
        self.assertEqual(read(self.batch / 'progress.json')['complete'], 7)
        self.assertFalse(list(self.batch.glob('*_result.json')))


class ServiceTests(Fixture):
    def test_host_uses_its_own_service_not_a_child_in_scheduler_cgroup(self):
        import unattended_services_v1 as services
        with patch.object(services, 'unit_active', return_value=False), \
                patch.object(services.subprocess, 'run') as start:
            record = services.launch_host(self.run)
        command = start.call_args.args[0]
        self.assertEqual(command[:2], ['systemd-run', '--user'])
        self.assertIn('--property=Restart=no', command)
        self.assertIn('--property=KillMode=control-group', command)
        self.assertTrue(record['independent_service'])

    def test_existing_unit_not_launched_again_if_reply_metadata_was_lost(self):
        import unattended_services_v1 as services
        with patch.object(services, 'unit_active', return_value=True), \
                patch.object(services.subprocess, 'run') as start:
            services.launch_host(self.run)
        start.assert_not_called()

    def test_existing_healthy_host_reused_without_loading_models(self):
        import unattended_services_v1 as services
        save(self.run / 'resident_host.json', dict(status='ready', process=execution.process_identity(os.getpid())))
        with patch.object(scheduler, 'verify_plan', return_value={'execution': policy.settings()}), \
                patch.object(services, 'health', return_value={'mm': {'model_loads': 1}, 'trellis': {'model_loads': 1}}), \
                patch.object(services.subprocess, 'Popen') as start:
            result = services.ensure(self.run)
        start.assert_not_called()
        self.assertEqual(result['mm']['model_loads'], 1)

    def test_stopped_host_is_not_silently_reloaded(self):
        import unattended_services_v1 as services
        save(self.run / 'resident_host.json', dict(status='stopped', process={'pid': os.getpid(), 'ticks': 'stale'}))
        with patch.object(scheduler, 'verify_plan', return_value={'execution': policy.settings()}), \
                patch.object(services.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(RuntimeError, 'explicit service recovery'):
                services.ensure(self.run)
        start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
