from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from continue_upstream_v2 import ExplicitContractController, failure_interface
from continue_upstream_v3 import TransactionController, pending_plan


class TransactionTests(unittest.TestCase):
    def setUp(self):
        self.attempt = dict(id='attempts/mm_001', status='rejected', receipt=dict(
            checks={'visible_RGB_unchanged': True}, evidence={'actual_prompt': 'old prompt'}, media=['image.png']))
        self.plan = dict(issue_id='issue_001', operation='default', parameters={'prompt': 'targeted revised prompt'})
        self.engine = SimpleNamespace(
            state=dict(issues=[dict(id='issue_001', stage='mm', attempt='attempts/mm_001')],
                rework_plans=[self.plan], reviews=[dict(attempt='attempts/mm_001', verdicts={'target_intent': False})],
                retrievals=[dict(issue_id='issue_001')]),
            contract=dict(stages=[dict(id='mm', rubrics={'target_intent': 'Open housing entrance'})]),
            latest=lambda stage: self.attempt)
        self.backend = SimpleNamespace(execute=Mock(return_value={'status': 'awaiting_review'}))
        self.controller = TransactionController(self.engine, self.backend)
        self.arguments = dict(issue_id='issue_001', operation='default', method_id='',
            parameters_json='{"prompt":"targeted revised prompt"}')

    def test_valid_plan_executes_once_without_accepting(self):
        with patch.object(ExplicitContractController, 'execute', return_value=self.plan):
            result = self.controller.execute('plan_rework', self.arguments)
        self.backend.execute.assert_called_once_with('mm', self.plan['parameters'], 'issue_001', None)
        self.assertFalse(result['artifact_accepted'])
        self.assertEqual(result['next_action'], 'review_stage')

    def test_invalid_plan_never_executes(self):
        with patch.object(ExplicitContractController, 'execute', side_effect=ValueError('Invalid frozen check')):
            with self.assertRaises(ValueError):
                self.controller.execute('plan_rework', self.arguments)
        self.backend.execute.assert_not_called()

    def test_novel_plan_requires_explicit_code(self):
        with patch.object(ExplicitContractController, 'execute', return_value=self.plan):
            self.controller.execute('plan_rework', dict(self.arguments, operation='novel'))
        self.backend.execute.assert_not_called()

    def test_failure_context_exposes_exact_names(self):
        result = failure_interface(self.engine, 'mm')
        self.assertEqual(result['expected_check_failed_exact_names'], ['target_intent'])
        self.assertIn('evidence.actual_prompt', result['evidence_refs_relative_to_receipt'])
        self.assertTrue(result['current_issue_already_retrieved'])

    def test_executed_plan_is_not_pending(self):
        self.assertEqual(pending_plan(self.engine), ('mm', self.plan))
        self.attempt['id'] = 'attempts/mm_002'
        self.assertIsNone(pending_plan(self.engine))


if __name__ == '__main__':
    unittest.main()
