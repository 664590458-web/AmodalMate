import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', list(sys.path)):
    from ops import continue_section_fit_review_v1 as hint
    import section_fit_trial_v1 as trial
    from test_stage_workflow_v1 import WorkflowFixture


class FailedCandidateReviewTests(WorkflowFixture):
    def failed(self):
        self.seed()
        attempt = self.state.latest('candidates')
        attempt.update(status='awaiting_review', joint_AB_observed=False)
        attempt['receipt'].update(hard_pass=False, checks=dict(worker_completed=False))
        self.state.commit()
        return attempt

    def test_existing_api_records_failure_without_joint_feedback(self):
        attempt = self.failed()
        count = len(self.state.data['downstream_feedback'])
        result = self.controller.execute('assembly', 'review_stage', dict(stage='candidates',
            token=attempt['artifact_hash'], verdicts=dict(target_identity=False),
            reason='Worker failed before candidate inspection; no usability conclusion.', symptoms=['worker_failed']))
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(len(self.state.data['downstream_feedback']), count)
        self.assertIsNone(self.state.latest('repair'))

    def test_failed_numeric_check_cannot_be_accepted(self):
        attempt = self.failed()
        result = self.controller.execute('assembly', 'review_stage', dict(stage='candidates',
            token=attempt['artifact_hash'], verdicts=dict(target_identity=True), reason='Cannot override hard failure.', symptoms=[]))
        self.assertEqual(result['status'], 'rejected')

    def test_success_still_requires_joint_feedback(self):
        self.seed()
        attempt = self.state.latest('candidates')
        attempt['status'] = 'awaiting_review'
        with self.assertRaises(ValueError):
            self.controller.execute('assembly', 'review_stage', dict(stage='candidates', token=attempt['artifact_hash'],
                verdicts=dict(target_identity=True), reason='Missing mandatory feedback.', symptoms=[]))

    def test_hint_does_not_override_actions_or_acceptance(self):
        self.assertIs(hint.Controller.execute, trial.Controller.execute)
        self.assertIs(hint.Controller.live, trial.Controller.live)


if __name__ == '__main__':
    unittest.main()
