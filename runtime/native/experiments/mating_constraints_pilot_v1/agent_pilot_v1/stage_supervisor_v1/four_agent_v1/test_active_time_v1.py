from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, object_hash, read, save
import active_time_v1 as clock
import fresh_evidence_runtime_v1 as runtime
import resource_budget
from test_unattended_execution_v1 import LIMITS


class ClockTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        spec = dict(resource_limits=LIMITS, **{runtime.policy.POLICY: runtime.policy.binding()})
        save(self.directory / 'spec.json', spec)
        save(self.directory / 'state.json', dict(spec_hash=object_hash(spec), transactions=[], attempts=[]))
        save(self.directory / 'release.json', dict(files={}))
        runtime.attach(self.directory)
        self.state = SimpleNamespace(directory=self.directory, spec=read(self.directory / 'spec.json'),
            data=read(self.directory / 'state.json'))

    def test_all_readers_share_accumulated_time_and_exclude_clean_pause(self):
        import acceptance_timeout_recovery_v1 as acceptance
        import body_repair_guidance_v1 as body
        wall, monotonic = [1000.], [100.]
        with patch.object(clock.time, 'time', side_effect=lambda: wall[0]), \
                patch.object(clock.time, 'monotonic', side_effect=lambda: monotonic[0]):
            with clock.session(self.directory), clock.scope():
                self.state.data['transactions'] = [dict(started_at=wall[0])]
                save(self.directory / 'state.json', self.state.data)
                wall[0], monotonic[0] = 1025., 125.
                self.assertEqual(clock.elapsed(self.directory), 25.)
            wall[0], monotonic[0] = 50000., 49100.
            self.assertEqual(clock.elapsed(self.directory), 25.)
            with clock.session(self.directory), clock.scope():
                wall[0], monotonic[0] = 50040., 49140.
                for reader in (runtime.execution.remaining_seconds, runtime.policy.remaining_seconds,
                        runtime.scheduler.remaining_seconds):
                    self.assertEqual(reader(self.directory), LIMITS['elapsed_seconds'] - 65.)
                self.assertEqual(acceptance.remaining_seconds(self.directory, self.state.spec), 235.)
                self.assertIsNone(resource_budget.check(self.state))
                self.assertIsNone(body.BASE_BUDGET_CHECK(self.state))
                self.state.data['attempts'] = [dict(stage='mm')] * 2
                self.assertEqual(body.BASE_BUDGET_CHECK(self.state, stage='mm')['limit'], 'mm_attempts')
                wall[0], monotonic[0] = 51000., 50100.
                self.assertEqual(resource_budget.check(self.state)['limit'], 'elapsed_seconds')
                self.assertEqual(acceptance.remaining_seconds(self.directory, self.state.spec), 0.)
            record = clock.load(self.directory)
            self.assertEqual(record['elapsed_seconds'], 1025.)
            self.assertEqual(len(record['sessions']), 2)
        self.assertEqual(self.state.data['transactions'][0]['started_at'], 1000.)

    def test_request_token_and_generation_usage_never_reset(self):
        with clock.session(self.directory), clock.scope():
            save(self.directory / 'agents/mm/api_ledger.json', [dict(usage={'total_tokens': LIMITS['reported_tokens']})])
            self.assertEqual(resource_budget.check(self.state)['limit'], 'reported_tokens')
        with clock.session(self.directory), clock.scope():
            self.assertEqual(resource_budget.check(self.state)['limit'], 'reported_tokens')
            save(self.directory / 'agents/mm/api_ledger.json', [dict(usage={'total_tokens': 1})] * LIMITS['model_requests'])
            self.assertEqual(resource_budget.check(self.state)['limit'], 'model_requests')

    def test_original_run_not_upgraded_and_exception_closes_new_clock(self):
        original = resource_budget.check
        with self.assertRaisesRegex(RuntimeError, 'synthetic stop'):
            with clock.session(self.directory), clock.scope():
                raise RuntimeError('synthetic stop')
        self.assertIsNone(clock.load(self.directory)['active'])
        self.assertIs(resource_budget.check, original)
        legacy = self.directory / 'legacy'
        save(legacy / 'spec.json', dict(resource_limits=LIMITS))
        save(legacy / 'state.json', dict(transactions=[dict(started_at=100)]))
        with clock.scope():
            self.assertEqual(runtime.policy.remaining_seconds(legacy, now=150), 250)

    def test_missing_started_clock_and_changed_binding_cannot_reset_budget(self):
        save(self.directory / 'state.json', dict(transactions=[dict(started_at=1)]))
        with self.assertRaisesRegex(ValueError, 'never reset usage'):
            clock.elapsed(self.directory)
        save(self.directory / 'state.json', dict(transactions=[], attempts=[]))
        with clock.session(self.directory):
            pass
        save(self.directory / 'release.json', dict(files={}, changed=True))
        with self.assertRaisesRegex(ValueError, 'frozen specification/release'):
            clock.elapsed(self.directory)

    def test_only_observed_dead_owner_can_be_closed_without_reset(self):
        with clock.session(self.directory):
            record = clock.load(self.directory)
            with self.assertRaises(BlockingIOError):
                clock.observed_stop(self.directory, record['active']['process'])
        record['active']['started_monotonic'] = time.monotonic() - 30
        record['active']['started_at'] = time.time() - 30
        record['active']['process'] = dict(pid=99999999, ticks='never', group=99999999, state='R')
        save(clock.path(self.directory), record)
        with self.assertRaisesRegex(ValueError, 'no budget reset'):
            clock.elapsed(self.directory)
        with self.assertRaisesRegex(ValueError, 'never silently forgive'):
            with clock.session(self.directory):
                pass
        clock.observed_stop(self.directory, record['active']['process'])
        self.assertGreaterEqual(clock.elapsed(self.directory), 30.)
        self.assertEqual(clock.load(self.directory)['sessions'][-1]['reason'], 'scheduler_observed_process_exit')

    def test_real_acceptance_sandbox_reads_the_new_clock_after_pause(self):
        import acceptance_timeout_recovery_v1 as acceptance
        with clock.session(self.directory):
            self.state.data['transactions'] = [dict(started_at=time.time() - 50000)]
            save(self.directory / 'state.json', self.state.data)
        root = self.directory / 'case'
        for name in ('outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json',
                'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply'):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'synthetic CPU-bound input')
        inputs = self.directory / 'input'
        save(inputs / 'request.json', dict(cases=[]))
        code = 'import json\njson.dump({"measurements":[]},open("/work/measurements.json","w"))'
        runner = acceptance.Runner(self.directory, self.state.spec, lambda: root)
        with clock.session(self.directory), clock.scope():
            self.assertEqual(runner(code, inputs, self.directory / 'sandbox'), dict(measurements=[]))
            with patch.object(clock, 'elapsed', return_value=LIMITS['elapsed_seconds']):
                with self.assertRaises(acceptance.AcceptanceBudgetExceeded):
                    runner(code, inputs, self.directory / 'exhausted')
            self.assertFalse((self.directory / 'exhausted/attempt_0').exists())


if __name__ == '__main__':
    unittest.main()
