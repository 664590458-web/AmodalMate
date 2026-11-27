import tempfile
import unittest
from pathlib import Path

from common import HERE, read, save
from resource_budget import check, pause, validate
from state import State


LIMITS = dict(model_requests=80, reported_tokens=2000000, elapsed_seconds=7200,
    mm_attempts=3, trellis_attempts=1)


class ResourceBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'cache')
        self.addCleanup(self.temporary.cleanup)
        self.state = State.create(Path(self.temporary.name), dict(resource_limits=LIMITS))

    def test_limits_validate_before_initialization(self):
        self.assertEqual(validate(LIMITS), LIMITS)
        for invalid in ({}, dict(LIMITS, mm_attempts=True), dict(LIMITS, trellis_attempts=0)):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_old_runs_are_unchanged(self):
        self.state.spec.pop('resource_limits')
        self.assertIsNone(check(self.state, 'trellis', now=99999999))

    def test_unknown_usage_still_counts_as_request(self):
        save(self.state.directory / 'agents/mm/api_ledger.json', [dict(status='failed')] * 80)
        evidence = check(self.state)
        self.assertEqual(evidence['limit'], 'model_requests')
        self.assertEqual(evidence['unknown_usage'], 80)

    def test_tokens_checked_at_next_boundary(self):
        save(self.state.directory / 'agents/assembly/api_ledger.json',
            [dict(usage=dict(total_tokens=2000001))])
        self.assertEqual(check(self.state)['limit'], 'reported_tokens')

    def test_generation_cap_does_not_block_review_or_downstream(self):
        self.state.data['attempts'] = [dict(stage='trellis', status='rejected')]
        self.assertIsNone(check(self.state))
        self.assertIsNone(check(self.state, 'solid'))
        self.assertEqual(check(self.state, 'trellis')['limit'], 'trellis_attempts')

    def test_clock_starts_with_first_request_not_preparation(self):
        self.assertIsNone(check(self.state, now=9000))
        self.state.data['transactions'] = [dict(started_at=100)]
        self.assertEqual(check(self.state, now=7300)['limit'], 'elapsed_seconds')

    def test_pause_keeps_evidence_and_is_not_geometry_failure(self):
        result = pause(self.state, dict(limit='model_requests', allowed=80, observed=80))
        self.assertFalse(result['geometry_failure'])
        self.assertEqual(read(self.state.path)['status'], 'paused_resource_budget')

    def test_geometry_prior_is_cpu_but_still_obeys_overall_budget(self):
        self.state.data['attempts'] = [dict(stage='mm', operation='default')] * 3
        self.assertEqual(check(self.state, 'mm')['limit'], 'mm_attempts')
        self.assertIsNone(check(self.state, 'mm', operation='geometry_prior'))
        self.state.data['attempts'] = [dict(stage='mm', operation='geometry_prior')] * 3
        self.assertIsNone(check(self.state, 'mm'))
        self.state.data['transactions'] = [dict(started_at=100)]
        self.assertEqual(check(self.state, 'mm', now=7300, operation='geometry_prior')['limit'], 'elapsed_seconds')


if __name__ == '__main__':
    unittest.main()
