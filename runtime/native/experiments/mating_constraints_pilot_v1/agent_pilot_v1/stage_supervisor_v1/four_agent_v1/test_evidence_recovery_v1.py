import copy
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
import evidence_recovery_v1 as recovery
import resource_budget
from ops.evidence_recovery_gallery_v1 import combined
from test_unattended_pipeline_v1 import PipelineTests


class RecoveryTests(unittest.TestCase):
    def test_every_remaining_time_reader_uses_the_same_active_clock(self):
        import acceptance_timeout_recovery_v1 as acceptance
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            directory = Path(temporary)
            spec = dict(resource_limits=dict(elapsed_seconds=10800))
            save(directory / 'spec.json', spec)
            save(directory / 'state.json', dict(transactions=[dict(started_at=100)]))
            active = dict(baseline_seconds=1000, activated_at=50000)
            with patch.object(recovery, 'activation', return_value=active), recovery.budget_scope(directory):
                for reader in (recovery.execution.remaining_seconds, recovery.unattended.remaining_seconds,
                        recovery.scheduler.remaining_seconds):
                    self.assertEqual(reader(directory, now=50100), 9700)
                    self.assertEqual(reader(directory, now=60000), 0)
                self.assertEqual(acceptance.remaining_seconds(directory, spec, now=50100), 9700)
                self.assertEqual(acceptance.remaining_seconds(directory, spec, now=60000), 0)

    def test_real_acceptance_sandbox_runs_after_pause_and_still_enforces_exhaustion(self):
        import acceptance_timeout_recovery_v1 as acceptance
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            directory = Path(temporary)
            spec = dict(resource_limits=dict(elapsed_seconds=10800))
            save(directory / 'spec.json', spec)
            save(directory / 'state.json', dict(transactions=[dict(started_at=100)]))
            root = directory / 'case'
            for name in ('outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json',
                    'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'bound CPU test source')
            inputs = directory / 'input'
            save(inputs / 'request.json', dict(cases=[]))
            code = 'import json\nfrom pathlib import Path\nPath("/work/measurements.json").write_text(json.dumps({"measurements": []}))'
            runner = acceptance.Runner(directory, spec, lambda: root)
            active = dict(baseline_seconds=1000, activated_at=time.time())
            with patch.object(recovery, 'activation', return_value=active), recovery.budget_scope(directory):
                self.assertEqual(runner(code, inputs, directory / 'sandbox'), dict(measurements=[]))
                report = read(directory / 'sandbox/execution.json')
                self.assertEqual(report['status'], 'executed')
                self.assertEqual(report['attempts'][0]['requested_seconds'], acceptance.INITIAL_SECONDS)
                active['activated_at'] = time.time() - 20000
                with self.assertRaises(acceptance.AcceptanceBudgetExceeded):
                    runner(code, inputs, directory / 'exhausted')
                self.assertFalse((directory / 'exhausted/attempt_0').exists())

    def test_nested_body_dispatch_uses_active_time_and_retains_generation_limits(self):
        import body_repair_guidance_v1 as body
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            directory = Path(temporary)
            limits = dict(elapsed_seconds=10800, model_requests=120, reported_tokens=4000000,
                mm_attempts=2, trellis_attempts=2)
            spec = dict(resource_limits=limits, **{body.POLICY: body.policy_binding()})
            save(directory / 'spec.json', spec)
            state = SimpleNamespace(directory=directory, spec=spec, data=dict(
                transactions=[dict(started_at=100)], attempts=[dict(stage='mm', operation='default')] * 2))
            active = dict(baseline_seconds=1000, activated_at=50000)
            with patch.object(recovery, 'activation', return_value=active), recovery.budget_scope(directory):
                with patch.object(resource_budget, 'check', body.check_budget):
                    self.assertIsNone(resource_budget.check(state, stage='assembly', now=50100))
                    self.assertIsNone(resource_budget.check(state, stage='mm', operation='novel', now=50100))
                    self.assertEqual(resource_budget.check(state, stage='mm', operation='default', now=50100)['limit'], 'mm_attempts')
                    self.assertEqual(resource_budget.check(state, stage='assembly', now=60000)['limit'], 'elapsed_seconds')

    def test_paused_time_excluded_without_resetting_usage(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            directory = Path(temporary)
            limits = dict(elapsed_seconds=10800, model_requests=2, reported_tokens=1000, mm_attempts=2, trellis_attempts=2)
            save(directory / 'spec.json', dict(resource_limits=limits))
            state = SimpleNamespace(directory=directory, spec=dict(resource_limits=limits),
                data=dict(transactions=[dict(started_at=100)], attempts=[dict(stage='mm', operation='default')]))
            active = dict(baseline_seconds=1000, activated_at=50000)
            with patch.object(recovery, 'activation', return_value=active), recovery.budget_scope(directory) as remaining:
                self.assertIsNone(resource_budget.check(state, now=50100))
                self.assertEqual(remaining(directory, now=50100), 9700)
                self.assertEqual(resource_budget.check(state, now=60000)['limit'], 'elapsed_seconds')
                save(directory / 'agents/mm/api_ledger.json', [dict(usage={'total_tokens': 10}), dict(usage={'total_tokens': 10})])
                self.assertEqual(resource_budget.check(state, now=50100)['limit'], 'model_requests')
            self.assertEqual(state.data['transactions'][0]['started_at'], 100)

    def test_worker_dispatch_changes_only_managed_wrapper(self):
        commands = []
        def launch(command, **kwargs):
            commands.append(command)
            return object()
        from contextlib import nullcontext
        with patch.object(recovery.execution, 'worker_scope', return_value=nullcontext()), \
                patch.object(recovery.subprocess, 'Popen', side_effect=launch):
            with recovery.worker_scope(HERE / 'runs/fixture'):
                recovery.subprocess.Popen(['python', '-B', str(HERE / 'unattended_worker_v1.py'), '--run', 'fixture'])
                recovery.subprocess.Popen(['python', '-B', str(HERE / 'serial_resident_v1.py')])
        self.assertEqual(commands[0][2], str(HERE / 'evidence_recovery_worker_v1.py'))
        self.assertEqual(commands[1][2], str(HERE / 'serial_resident_v1.py'))

    def test_display_keeps_fixed_baseline_and_marks_recovery_separately(self):
        baseline = dict(status='finished', current=None, cases=[dict(run_name='passed', status='complete'),
            dict(run_name='failed', status='unresolved', result=dict(reason='original'))])
        saved = copy.deepcopy(baseline)
        updated = combined(baseline, dict(status='running', current='failed', cases=[dict(run_name='failed', status='running')]))
        self.assertEqual(baseline, saved)
        self.assertEqual(updated['cases'][0]['status'], 'complete')
        self.assertEqual(updated['cases'][1]['status'], 'running')
        self.assertEqual(updated['current'], 'failed')


class RecoveryIntegrationTests(unittest.TestCase):
    def setUp(self):
        original_temporary = tempfile.TemporaryDirectory
        def workspace(*args, **kwargs):
            if kwargs.get('dir') == HERE:
                kwargs['dir'] = HERE / 'runs'
            return original_temporary(*args, **kwargs)
        with patch.object(tempfile, 'TemporaryDirectory', side_effect=workspace):
            PipelineTests.setUp(self)
        self.seed = PipelineTests.seed.__get__(self)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'batches')
        self.addCleanup(self.temporary.cleanup)
        batch = Path(self.temporary.name)
        destination = batch / 'recoveries/repair_v1'
        save(batch / 'plan.json', dict(test_only=True))
        row = dict(run_name=self.directory.name, baseline_seconds=1,
            controls={name: digest(self.directory / name) for name in ('spec.json', 'release.json', 'state.json')})
        plan = dict(binding=recovery.binding(), user_statement='Synthetic CPU-only recovery test',
            batch=str(batch), base_plan_sha256=digest(batch / 'plan.json'), cases=[row])
        save(destination / 'plan.json', plan)
        save(recovery.folder(self.directory) / 'authorization.json', dict(recovery=str(destination),
            plan_sha256=digest(destination / 'plan.json')))
        save(recovery.folder(self.directory) / 'activation.json', dict(authorization_sha256=digest(
            recovery.folder(self.directory) / 'authorization.json'), activated_at=time.time(), baseline_seconds=1,
            diagnostic_window=object_hash([self.state.next_stage(), self.state.data['current']])))
        controller = type('CPURecoveryController', (recovery.RecoveryMixin, recovery.controller_module.Controller), {})
        self.controller = controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    def test_real_isolated_worker_and_actual_media_delivery(self):
        code = ('from PIL import Image\nimport json\n'
            'Image.new("RGB",(12,12),"red").save("/work/first.png")\n'
            'Image.new("RGB",(14,14),"blue").save("/work/second.png")\n'
            'json.dump({"measured":True,"media":["/work/first.png","/work/second.png"]},open("/work/diagnosis.json","w"))\n')
        with recovery.budget_scope(self.directory), recovery.worker_scope(self.directory):
            result = self.controller.execute('mm', 'diagnose', dict(code=code))
        self.assertEqual(result['status'], 'completed', result)
        messages = self.controller.snapshot('mm')
        import json
        serialized = json.dumps(messages)
        self.assertIn('first.png', serialized)
        self.assertIn('second.png', serialized)
        self.assertEqual(self.state.data[recovery.POLICY]['diagnostic_window']['count'], 4)
        self.assertNotEqual(self.state.data['status'], 'complete')
        records = [read(path) for path in (self.directory / 'unattended/workers').glob('*.json')]
        self.assertEqual(records[-1]['state'], 'completed')


if __name__ == '__main__':
    unittest.main()
