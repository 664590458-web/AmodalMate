import copy
from pathlib import Path
import unittest

from common import object_hash
from diagnostic_checkpoint_v1 import migrate, relocate


class DiagnosticCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.ancestor, self.source, self.destination = map(Path, ('/prior', '/paused', '/continued'))
        findings = dict(media=['/prior/diagnostics/diagnostic_004/render.png'], volume=12.5)
        record = dict(id='diagnostic_004', owner='assembly', status='completed', findings=findings,
            result_hash=object_hash(findings), root='/prior/diagnostics/diagnostic_004/workspace')
        self.original = dict(diagnostics=[record], histories=[dict(result=copy.deepcopy(record))],
            current=dict(solid='solid_000'), counters=dict(requests=35))
        self.paused = relocate(self.original, self.ancestor, self.source)

    def migrate(self):
        return migrate(self.paused, self.source, self.destination, self.original, self.ancestor)

    def test_restores_canonical_findings_without_changing_hash_or_originals(self):
        before = copy.deepcopy(self.paused)
        result, bindings = self.migrate()
        self.assertEqual(self.paused, before)
        row = result['diagnostics'][0]
        self.assertEqual(row['result_hash'], self.original['diagnostics'][0]['result_hash'])
        self.assertEqual(object_hash(row['findings']), row['result_hash'])
        self.assertEqual(row['findings'], self.original['diagnostics'][0]['findings'])
        self.assertTrue(row['root'].startswith('/continued/'))
        self.assertEqual(len(bindings), 1)
        self.assertEqual(result['counters'], self.paused['counters'])

    def test_history_references_keep_same_verified_findings(self):
        result, _ = self.migrate()
        self.assertEqual(result['histories'][0]['result'], result['diagnostics'][0])

    def test_valid_hash_bound_findings_do_not_relocate_again(self):
        self.paused = copy.deepcopy(self.original)
        result, bindings = self.migrate()
        self.assertFalse(bindings)
        self.assertEqual(result['diagnostics'][0]['findings'], self.original['diagnostics'][0]['findings'])

    def test_changed_measurement_rejected(self):
        self.paused['diagnostics'][0]['findings']['volume'] += 1
        with self.assertRaisesRegex(ValueError, 'more than'):
            self.migrate()

    def test_changed_owner_rejected(self):
        self.paused['diagnostics'][0]['owner'] = 'mm'
        with self.assertRaisesRegex(ValueError, 'more than'):
            self.migrate()

    def test_changed_history_findings_rejected(self):
        self.paused['histories'][0]['result']['findings']['volume'] += 1
        with self.assertRaisesRegex(ValueError, 'reference'):
            self.migrate()

    def test_invalid_ancestor_rejected(self):
        self.original['diagnostics'][0]['findings']['volume'] += 1
        with self.assertRaisesRegex(ValueError, 'more than'):
            self.migrate()

    def test_running_diagnostic_rejected(self):
        self.paused['diagnostics'][0]['status'] = 'running'
        with self.assertRaisesRegex(ValueError, 'Unfinished'):
            self.migrate()

    def test_verified_compact_history_retains_summary_not_false_full_hash(self):
        def summary(findings):
            return dict(media=findings['media'])

        self.paused['histories'][0]['result']['findings'] = summary(self.paused['diagnostics'][0]['findings'])
        result, _ = migrate(self.paused, self.source, self.destination, self.original, self.ancestor, summary)
        self.assertEqual(result['histories'][0]['result']['findings'], summary(self.original['diagnostics'][0]['findings']))
        self.assertEqual(result['histories'][0]['result']['result_hash'], self.original['diagnostics'][0]['result_hash'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
