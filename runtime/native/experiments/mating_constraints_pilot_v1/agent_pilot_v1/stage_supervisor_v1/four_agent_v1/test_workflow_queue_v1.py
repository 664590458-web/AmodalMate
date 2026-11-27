from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import HERE, digest, object_hash, read, save
import workflow_policy_v1 as policy
import workflow_queue_v1 as queue
import workflow_runtime_v1 as runtime


class QueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'batches')
        self.addCleanup(temporary.cleanup)
        self.batch = Path(temporary.name)
        runs = []
        for label in ('slow', 'fast', 'middle'):
            workspace = tempfile.TemporaryDirectory(prefix='cpu_queue_' + label, dir=HERE / 'runs')
            self.addCleanup(workspace.cleanup)
            directory = Path(workspace.name)
            runs.append(directory)
            save(directory / 'state.json', dict(status='active'))
            save(directory / 'spec.json', {})
        self.directories = runs
        self.plan = dict(version=runtime.fresh.scheduler.POLICY, cases=[], scripts={},
            resource_limits=dict(elapsed_seconds=10800), execution=runtime.fresh.policy.settings(),
            policy=runtime.batch_binding(), **{policy.POLICY: policy.binding()})
        save(self.batch / 'plan.json', self.plan)
        save(self.batch / 'queue.json', dict(status='prepared', current=None,
            plan_sha256=digest(self.batch / 'plan.json'), cases=[dict(run_name=path.name,
                status='pending', launches=0, resumes=0) for path in runs]))

    def test_actual_scheduler_finishes_current_case_before_next_case(self):
        calls, outcomes = [], {}
        slow = self.directories[0].name

        def execute(batch, row, plan):
            calls.append(row['run_name'])
            deferred = row['run_name'] == slow and row['launches'] < 3
            outcomes[row['run_name']] = dict(status='deferred' if deferred else 'complete',
                category='cooperative_slice' if deferred else 'complete', completion=not deferred,
                controller_status='paused_workflow_slice' if deferred else 'complete',
                scope='case', retryable=deferred, geometry_verdict='not_established' if deferred else 'accepted')
            return dict(seconds=100, exit_code=0)

        def outcome(directory):
            return outcomes.get(directory.name, dict(status='execution_failed', completion=False,
                category='checkpoint_recovery', scope='case', retryable=True))

        with patch.object(queue.shutil, 'disk_usage', return_value=SimpleNamespace(free=200 * 1024**3)):
            result = queue.run_batch(self.batch, execute=execute, health=lambda: dict(ready=True),
                remaining=lambda directory: 5000, outcome_fn=outcome)
        self.assertEqual(calls, [slow, slow, slow, *[path.name for path in self.directories[1:]]])
        self.assertEqual(result['status'], 'finished')
        self.assertTrue(all(row['status'] == 'complete' for row in result['cases']))
        report = read(self.batch / 'progress.json')
        self.assertEqual(report['complete'], 3)
        self.assertEqual(report['cases'][0]['cumulative_process_seconds'], 300)
        self.assertEqual(report['automatic_resumes'], 2)
        self.assertFalse(any((path / 'memory').exists() for path in self.directories))

    def test_budget_exhausted_difficult_case_does_not_loop_or_prevent_other_cases(self):
        calls = []

        def execute(batch, row, plan):
            calls.append(row['run_name'])
            return dict(seconds=5)

        def outcome(directory):
            return dict(status='deferred', completion=False, controller_status='paused_workflow_slice',
                category='cooperative_slice', scope='case', retryable=True)

        with patch.object(queue.shutil, 'disk_usage', return_value=SimpleNamespace(free=200 * 1024**3)):
            result = queue.run_batch(self.batch, execute=execute, health=lambda: {},
                remaining=lambda directory: 0, outcome_fn=outcome)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(row['status'] == 'unresolved' for row in result['cases']))
        self.assertEqual(read(self.batch / 'progress.json')['complete'], 0)

    def test_shared_environment_fault_pauses_before_generating(self):
        execute = Mock()
        with patch.object(queue.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            result = queue.run_batch(self.batch, execute=execute, health=Mock())
        self.assertEqual(result['status'], 'paused_shared_resource')
        execute.assert_not_called()

    def test_wrong_runtime_and_mutated_plan_are_rejected(self):
        with self.assertRaises(ValueError):
            runtime.fresh.scheduler.verify_plan(self.batch)
        self.assertEqual(runtime.verify_batch(self.batch), self.plan)
        plan = read(self.batch / 'plan.json')
        plan[policy.POLICY]['settings']['first_slice_seconds'] = 3
        save(self.batch / 'plan.json', plan)
        with self.assertRaises(ValueError):
            runtime.verify_batch(self.batch)

    def test_worker_and_host_routes_are_explicit_without_reloading_models(self):
        with patch.object(runtime.resident_pool, 'ensure') as ensure, patch.object(runtime.subprocess, 'run') as launch:
            with runtime.runtime_scope():
                runtime.fresh.services.ensure(self.batch)
        ensure.assert_called_once_with(self.batch)
        launch.assert_not_called()
        commands = []
        with patch.object(runtime.subprocess, 'Popen', side_effect=lambda command, **kwargs: commands.append(command)):
            with runtime.runtime_scope():
                runtime.subprocess.Popen(['python', '-u', '-B', str(HERE / 'ops/unattended_v1.py'), 'case'])
        self.assertEqual(commands[0][3], str(HERE / 'ops/workflow_v1.py'))

    def test_report_retry_is_separate_from_geometry_and_persistently_bounded(self):
        attempts = []

        def render(batch):
            attempts.append(batch)
            if len(attempts) == 1:
                raise ValueError('temporary image conversion fault')
            (batch / 'index.html').write_text('<html>CPU report</html>')

        result = queue.deliver_report(self.batch, render=render)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(len(attempts), 2)
        self.assertFalse(result['geometry_rerun'])
        again = Mock()
        queue.deliver_report(self.batch, render=again)
        again.assert_not_called()
        saved = read(self.batch / 'queue.json')
        saved['status'] = 'finished'
        save(self.batch / 'queue.json', saved)
        broken = Mock(side_effect=ValueError('persistent display fault'))
        self.assertEqual(queue.deliver_report(self.batch, render=broken)['status'], 'pending')
        queue.deliver_report(self.batch, render=broken)
        self.assertEqual(broken.call_count, 1 + self.plan[policy.POLICY]['settings']['delivery_retries'])


if __name__ == '__main__':
    unittest.main()
