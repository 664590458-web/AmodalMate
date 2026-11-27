from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import HERE, digest, read, save
from ops import continue_after_user_skip_v1 as entry


class SkipTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.batch = self.root / 'batches/fixture'
        cancelled = self.root / 'runs/cancelled/state.json'
        save(cancelled, dict(status='cancelled_by_user'))
        record = self.root / 'reports/cancellation.json'
        save(record, dict(run_name='cancelled', automatic_resume=False, state_after_sha256=digest(cancelled)))
        save(self.batch / 'skipped_cases.json', dict(cases=[dict(run_name='cancelled', authorization=str(record), authorization_sha256=digest(record))]))
        self.base = dict(cases=[dict(run_name='cancelled', allowance={'model_requests':10}),
            dict(run_name='remaining', allowance={'model_requests':20})])
        save(self.batch / entry.ORIGINAL_POLICY / 'plan.json', self.base)
        save(self.batch / entry.ORIGINAL_POLICY / 'queue.json', dict(status='paused_for_user_skip'))
        save(self.batch / 'queue_pause.json', dict(paused=True))
        self.addCleanup(patch.stopall)
        patch.object(entry, 'ROOT', self.root).start()
        patch.object(entry, 'ORIGINAL_VERIFY', return_value=self.base).start()

    def test_cancelled_case_is_excluded_without_changing_remaining_allowance(self):
        with patch.object(entry.previous, 'verify_unstarted') as eligible:
            plan = entry.prepare(self.batch, 'Skip cancelled and continue remaining cases')
        self.assertEqual(plan['cases'], [self.base['cases'][1]])
        self.assertEqual(plan['cancelled_cases'], ['cancelled'])
        eligible.assert_called_once_with(self.root / 'runs/remaining', self.base['cases'][1])
        self.assertEqual(read(self.batch / entry.ORIGINAL_POLICY / 'plan.json'), self.base)

    def test_uncancelled_state_cannot_be_silently_skipped(self):
        save(self.root / 'runs/cancelled/state.json', dict(status='active'))
        with self.assertRaises(ValueError):
            entry.verify_skips(self.batch)

    def test_changed_cancellation_authority_is_rejected(self):
        save(self.root / 'reports/cancellation.json', dict(run_name='another'))
        with self.assertRaises(ValueError):
            entry.verify_skips(self.batch)


if __name__ == '__main__':
    unittest.main()
