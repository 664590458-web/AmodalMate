from contextlib import nullcontext
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, PROJECT, digest, load, object_hash, read, save
import fresh_evidence_runtime_v1 as runtime
import fresh_evidence_worker_v1 as worker
import resource_budget
import test_unattended_pipeline_v1 as pipeline_tests
from test_unattended_execution_v1 import LIMITS


class BindingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.spec = dict(resource_limits=LIMITS, unattended_execution_v1=runtime.policy.binding())
        self.spec[runtime.policy.POLICY] = self.spec.pop('unattended_execution_v1')
        save(self.directory / 'spec.json', self.spec)
        save(self.directory / 'state.json', dict(spec_hash=object_hash(self.spec), attempts=[], transactions=[]))
        save(self.directory / 'release.json', dict(files={}))

    def test_fresh_binding_preserves_limits_and_requires_matching_release(self):
        runtime.attach(self.directory)
        self.assertEqual(runtime.verify(self.directory), runtime.binding())
        spec = read(self.directory / 'spec.json')
        self.assertEqual(spec['resource_limits'], LIMITS)
        self.assertFalse(spec[runtime.POLICY]['extra_recovery_budget'])
        release = read(self.directory / 'release.json')
        release['files'][str(HERE / 'fresh_evidence_worker_v1.py')] = 'changed'
        save(self.directory / 'release.json', release)
        with self.assertRaisesRegex(ValueError, 'frozen release'):
            runtime.verify(self.directory)

    def test_existing_attempt_or_transaction_cannot_be_upgraded(self):
        for key in ('attempts', 'transactions'):
            state = dict(spec_hash=object_hash(self.spec), attempts=[], transactions=[])
            state[key] = [dict(id='old')]
            save(self.directory / 'state.json', state)
            before = digest(self.directory / 'spec.json')
            with self.assertRaisesRegex(ValueError, 'fresh initialization'):
                runtime.attach(self.directory)
            self.assertEqual(before, digest(self.directory / 'spec.json'))

    def test_old_run_and_duplicate_binding_refused(self):
        with self.assertRaisesRegex(ValueError, 'no silent upgrade'):
            runtime.verify(self.directory)
        runtime.attach(self.directory)
        with self.assertRaisesRegex(ValueError, 'fresh initialization'):
            runtime.attach(self.directory)

    def test_initializer_is_bound_without_recovery_clock_or_extra_diagnostics(self):
        checker = resource_budget.check
        with patch.object(runtime, 'BASE_INITIALIZE', return_value=self.directory) as initialize:
            self.assertEqual(runtime.initialize('source', resource_limits=LIMITS), self.directory)
            initialize.assert_called_once_with('source', resource_limits=LIMITS)
        self.assertIs(resource_budget.check, checker)
        self.assertNotIn('diagnostic_window', runtime.EvidenceMixin.__dict__)
        self.assertNotIn('evidence_recovery_v1', read(self.directory / 'spec.json'))

    def test_scope_redirects_only_managed_case_and_worker(self):
        runtime.attach(self.directory)
        commands = []

        def launch(command, *args, **kwargs):
            commands.append(command)
            return object()

        original_initializer = runtime.scheduler.initialize
        with patch.object(runtime.subprocess, 'Popen', side_effect=launch), \
                patch.object(runtime.execution, 'worker_scope', return_value=nullcontext()):
            with runtime.runtime_scope():
                self.assertIs(runtime.scheduler.initialize, runtime.initialize)
                runtime.subprocess.Popen(['python', '-u', '-B', str(HERE / 'ops/unattended_v1.py'), 'case'])
                with runtime.worker_scope(self.directory):
                    runtime.subprocess.Popen(['python', '-B', str(HERE / 'unattended_worker_v1.py')])
                    runtime.subprocess.Popen(['python', '-B', str(HERE / 'serial_resident_v1.py')])
        self.assertIs(runtime.scheduler.initialize, original_initializer)
        self.assertEqual(commands[0][3], str(HERE / 'ops/fresh_evidence_v1.py'))
        self.assertEqual(commands[1][2], str(HERE / 'fresh_evidence_worker_v1.py'))
        self.assertEqual(commands[2][2], str(HERE / 'serial_resident_v1.py'))

    def test_worker_installs_actual_preflight_and_restores_it(self):
        runtime.attach(self.directory)
        original = worker.preflight.BASE_PREFLIGHT
        installed = []
        with patch.object(worker.original, 'main', side_effect=lambda arguments: installed.append(worker.preflight.BASE_PREFLIGHT)):
            worker.main(['--run', str(self.directory)])
        self.assertEqual(installed, [worker.evidence.preflight])
        self.assertIs(worker.preflight.BASE_PREFLIGHT, original)

    def test_preflight_report_requires_current_attempt_code_and_b_permission(self):
        root = self.directory / 'attempts/assembly_000'
        definition = dict(code='print(1)', definition=dict(metric='distance'))
        save(root / 'worker_job.json', dict(acceptance_preflight=definition))
        report = dict(evidence_schema='preflight_runtime_evidence_v1',
            code_sha256=object_hash(definition['code']), definition_sha256=object_hash(definition['definition']))
        save(root / 'acceptance_preflight/report.json', report)
        state = SimpleNamespace(directory=self.directory, latest=lambda stage: dict(id='assembly_000'))
        with patch('interface_access.b_available', return_value=True):
            for role in ('mm', 'trellis'):
                self.assertIsNone(runtime.execution_evidence(state, role))
            for role in ('assembly', 'global'):
                self.assertFalse(runtime.execution_evidence(state, role)['geometry_accepted'])
            report['code_sha256'] = 'changed'
            save(root / 'acceptance_preflight/report.json', report)
            self.assertIsNone(runtime.execution_evidence(state, 'assembly'))
        with patch('interface_access.b_available', return_value=False):
            self.assertIsNone(runtime.execution_evidence(state, 'global'))

    def test_old_batch_refused_and_unfinished_predecessor_not_prepared(self):
        with patch.object(runtime.scheduler, 'verify_plan', return_value=dict()):
            with self.assertRaisesRegex(ValueError, 'own frozen batch'):
                runtime.verify_batch(self.directory)
        save(self.directory / 'queue.json', dict(status='running'))
        save(self.directory / 'config.json', dict(wait_for_recovery=str(self.directory)))
        with patch.object(runtime.scheduler, 'prepare') as prepare:
            with self.assertRaisesRegex(ValueError, 'not finished'):
                runtime.prepare(self.directory / 'config.json', self.directory / 'batch')
            prepare.assert_not_called()

    def test_canonical_default_routes_new_work_without_optional_repair_flag(self):
        import workflow_runtime_v1 as current_runtime
        entry = load('default_entry_cpu_test', PROJECT / 'run_v1.py')
        arguments = ['prepare', '--config', str(self.directory / 'config.json'),
            '--batch', str(HERE / 'batches/synthetic_not_created'), '--send']
        with patch.object(current_runtime, 'prepare', return_value='cpu_only') as prepare:
            self.assertEqual(entry.main(arguments), 'cpu_only')
            prepare.assert_called_once()
        save(self.directory / 'plan.json', dict(version='legacy'))
        with self.assertRaises(SystemExit), patch.object(runtime, 'run_batch') as run:
            entry.main(['run', '--batch', str(self.directory), '--send'])
        run.assert_not_called()

    def test_new_batch_policy_rejects_legacy_entry(self):
        plan = dict(version=runtime.scheduler.POLICY, execution=runtime.policy.settings(), scripts={},
            policy=runtime.batch_binding(), **{runtime.POLICY: runtime.binding()})
        save(self.directory / 'plan.json', plan)
        save(self.directory / 'queue.json', dict(plan_sha256=digest(self.directory / 'plan.json')))
        with self.assertRaisesRegex(ValueError, 'Frozen batch policy/plan changed'):
            runtime.scheduler.verify_plan(self.directory)
        self.assertEqual(runtime.verify_batch(self.directory), plan)
        with runtime.runtime_scope():
            self.assertEqual(runtime.scheduler.verify_plan(self.directory), plan)

    def test_resident_launcher_uses_new_host_entry_without_starting_services(self):
        calls = []
        with patch.object(runtime.services, 'unit_active', return_value=False), \
                patch.object(runtime.subprocess, 'run', side_effect=lambda command, **kwargs: calls.append(command)):
            runtime.launch_host(self.directory)
        self.assertEqual(len(calls), 1)
        command = calls[0]
        self.assertIn(str(HERE / 'ops/fresh_evidence_v1.py'), command)
        self.assertNotIn(str(HERE / 'ops/unattended_v1.py'), command)
        self.assertNotIn('stop', command)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        original_temporary = tempfile.TemporaryDirectory

        def workspace(*args, **kwargs):
            if kwargs.get('dir') == HERE:
                kwargs['dir'] = HERE / 'runs'
            return original_temporary(*args, **kwargs)

        with patch.object(tempfile, 'TemporaryDirectory', side_effect=workspace):
            pipeline_tests.PipelineTests.setUp(self)
        runtime.attach(self.directory)
        controller = type('FreshEvidenceCPUController', (runtime.EvidenceMixin, runtime.controllers.Controller), {})
        self.controller = controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend
        session = runtime.clock.session(self.directory)
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)

    seed = pipeline_tests.PipelineTests.seed
    assembly = pipeline_tests.PipelineTests.assembly
    review_assembly = pipeline_tests.PipelineTests.review_assembly
    register = pipeline_tests.PipelineTests.register
    acceptance_review = pipeline_tests.PipelineTests.acceptance_review

    def test_real_diagnostics_deliver_multiple_groups_with_original_budget(self):
        original_limits = copy.deepcopy(self.state.spec['resource_limits'])
        with runtime.worker_scope(self.directory):
            for color in ('red', 'blue'):
                code = ('from PIL import Image\nimport json\n'
                    f'Image.new("RGB",(12,12),"{color}").save("/work/{color}.png")\n'
                    f'json.dump({{"measured":True,"media":["/work/{color}.png"]}},open("/work/diagnosis.json","w"))\n')
                result = self.controller.execute('mm', 'diagnose', dict(code=code))
                self.assertEqual(result['status'], 'completed', result)
        snapshot = json.dumps(self.controller.snapshot('mm'))
        self.assertIn('red.png', snapshot)
        self.assertIn('blue.png', snapshot)
        self.assertIn('Fresh-run evidence/runtime repairs', snapshot)
        self.assertNotIn('extra_executions', json.dumps(self.state.data))
        self.assertEqual(self.state.spec['resource_limits'], original_limits)
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.assertTrue(all(isinstance(value, runtime.transport.Transport) for value in self.controller.transports().values()))

    def test_actual_acceptance_worker_records_frames_and_keeps_independent_review(self):
        with runtime.worker_scope(self.directory):
            pipeline_tests.PipelineTests.test_real_assembly_keeps_independent_checks_and_global_review(self)
        attempt = self.state.latest('assembly')
        report = read(self.directory / 'attempts' / attempt['id'] / 'acceptance_preflight/report.json')
        self.assertEqual(report['evidence_schema'], 'preflight_runtime_evidence_v1')
        self.assertEqual(len(report['frames']), 2)
        self.assertTrue(report['thresholds_unchanged'])
        self.assertFalse(report['geometry_acceptance'])

    def test_actual_controller_decisions_use_new_runtime_without_network(self):
        with runtime.runtime_scope():
            pipeline_tests.PipelineTests.test_actual_live_loop_needs_no_external_model_for_contract_replay(self)


if __name__ == '__main__':
    unittest.main()
