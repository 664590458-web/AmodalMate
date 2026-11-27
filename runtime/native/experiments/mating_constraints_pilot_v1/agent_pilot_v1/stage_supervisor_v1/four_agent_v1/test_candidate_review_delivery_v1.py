import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import technical_diagnostics_v1 as technical


class CandidateDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.review={'artifact_hash':'candidate-hash','verdict':'accepted','report':{
            'selected_id':'pivot','selection_reason':'pin and bore',
            'alternatives':[{'id':'pivot','disposition':'selected'},{'id':'fixed','disposition':'rejected'}]}}
        self.attempt={'id':'candidates_001','status':'accepted','artifact_hash':'candidate-hash',
            'review':{'verdicts':{'target_identity':True}},'candidate_review':self.review}
        self.state=SimpleNamespace(data={'current':{'candidates':'candidates_001'},'workflow':{}},
            latest=lambda stage:self.attempt if stage=='candidates' else None,role=lambda:'global')

    def test_global_receives_exact_persisted_candidate_comparison(self):
        original=copy.deepcopy(self.attempt)
        packet=technical.persisted_reviews(self.state,'global')
        self.assertEqual(packet['candidates']['candidate_review'],self.review)
        self.assertEqual(self.attempt,original)

    def test_owner_receives_own_review_but_upstream_roles_do_not(self):
        self.assertIn('candidates',technical.persisted_reviews(self.state,'assembly'))
        self.assertEqual(technical.persisted_reviews(self.state,'mm'),{})
        self.assertEqual(technical.persisted_reviews(self.state,'trellis'),{})

    def test_invalidated_or_hash_mismatched_reviews_are_not_forwarded(self):
        self.attempt['candidate_review']['artifact_hash']='old-hash'
        self.assertNotIn('candidate_review',technical.persisted_reviews(self.state,'global')['candidates'])
        self.attempt['status']='invalidated'
        self.assertEqual(technical.persisted_reviews(self.state,'global'),{})

    def test_final_context_contains_review_even_without_a_technical_failure(self):
        messages=[{'role':'system','content':'original'}]
        with patch.object(technical,'option',return_value={'available':False}):
            result=technical.enrich(messages,self.state,'global')
        self.assertIn('selection_reason',result[0]['content'])
        self.assertIn('alternatives',result[0]['content'])
        self.assertEqual(messages[0]['content'],'original')


if __name__=='__main__':unittest.main()
