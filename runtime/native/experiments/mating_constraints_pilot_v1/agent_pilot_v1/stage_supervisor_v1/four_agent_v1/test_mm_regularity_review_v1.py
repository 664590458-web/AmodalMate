import copy
import json
import unittest

from common import object_hash, save
import body_repair_guidance_v1 as body_policy
import mm_regularity_review_v1 as policy
import test_body_repair_guidance_v1 as body_fixtures
import test_workflow_contracts_v1 as fixtures
import workflow_actions_v1 as actions
import workflow_contracts_v1 as contracts
import workflow_policy_v1


def record(decision='keep', applicability='supported', match='consistent'):
    return dict(applicability=applicability, visible_basis='Visible A has parallel strip edges, a rounded end and repeated openings.',
        completion_match=match, comparison='Compare the current hidden-end contour, face continuity and opening arrangement with a symmetric continuation hypothesis; hidden length remains uncertain.',
        decision=decision)


def body(decision='keep', applicability='supported', match='consistent'):
    result = fixtures.body()
    result['regularity_review'] = record(decision, applicability, match)
    if decision != 'keep':
        result.update(classification='main_shape_defect' if decision == 'correct' else 'unresolved',
            repair_action='mm_geometry_prior' if decision == 'correct' else 'diagnose_geometry')
    return result


def enable(state):
    state.spec['workflow_convergence_v1'] = {policy.POLICY: policy.binding()}
    return state


class RegularityContractTests(unittest.TestCase):
    def test_MM_schema_requires_decision_in_existing_review(self):
        state = enable(fixtures.state_for())
        schema = actions.schema(state, 'mm', 'review_stage')
        self.assertIn('regularity_review', schema['properties']['body_assessment']['required'])
        self.assertEqual(schema['properties']['body_assessment']['properties']['regularity_review'], policy.SCHEMA)

    def test_global_handoff_requires_its_own_decision(self):
        state = enable(fixtures.state_for('trellis', pending=dict(kind='handoff', stage='mm')))
        schema = actions.schema(state, 'global', 'approve_handoff')
        self.assertIn('regularity_review', schema['properties']['body_assessment']['required'])

    def test_old_05701_local_detail_pass_is_incomplete(self):
        state = enable(fixtures.state_for())
        arguments = fixtures.review(state)
        arguments['body_assessment'].pop('regularity_review', None)
        arguments['body_assessment'].update(classification='local_detail',
            evidence='The concealed left end is squared with a triangular highlight; no concrete main-body contradiction warrants geometric correction.')
        with self.assertRaisesRegex(contracts.ContractError, 'regularity_review'):
            actions.validate(state, 'mm', 'review_stage', arguments)
        self.assertEqual(state.latest('mm')['status'], 'awaiting_review')

    def test_supported_deviation_cannot_hide_as_local_detail(self):
        value = body(match='deviates')
        value['classification'] = 'local_detail'
        with self.assertRaisesRegex(contracts.ContractError, 'requires correction'):
            policy.validate(value, True)

    def test_correction_routes_without_automatic_execution(self):
        state = enable(fixtures.state_for())
        arguments = fixtures.review(state)
        arguments['body_assessment'] = body('correct', match='deviates')
        arguments['verdicts']['body_consistency'] = False
        self.assertEqual(actions.validate(state, 'mm', 'review_stage', arguments), arguments)
        self.assertEqual(state.latest('mm')['status'], 'awaiting_review')

    def test_pending_correction_cannot_pass_MM_or_global(self):
        for role, action, pending in [('mm', 'review_stage', None),
                ('global', 'approve_handoff', dict(kind='handoff', stage='mm'))]:
            state = enable(fixtures.state_for(pending=pending))
            arguments = fixtures.review(state) if role == 'mm' else dict(accepted=True,
                reason='Current body assessed.', partner_review=dict(token='current-B', observations=['B is planar.'], constraints=[], uncertainties=[]))
            arguments['body_assessment'] = body('correct', match='deviates')
            with self.subTest(role=role), self.assertRaisesRegex(contracts.ContractError, 'Reject the current MM'):
                actions.validate(state, role, action, arguments)

    def test_unsupported_symmetry_is_not_forced(self):
        for applicability in ('uncertain', 'not_applicable'):
            value = body(applicability=applicability, match='uncertain')
            self.assertEqual(policy.validate(value, True)['decision'], 'keep')
            value.update(body('correct', applicability=applicability, match='deviates'))
            with self.assertRaisesRegex(contracts.ContractError, 'do not force symmetry'):
                policy.validate(value, False)

    def test_diagnose_is_not_approval_and_must_match_body_action(self):
        value = body('diagnose', applicability='uncertain', match='uncertain')
        self.assertEqual(policy.validate(value, False)['decision'], 'diagnose')
        value['repair_action'] = 'none'
        with self.assertRaisesRegex(contracts.ContractError, 'agree'):
            policy.validate(value, False)

    def test_corrected_result_needs_fresh_explicit_review(self):
        value = body()
        self.assertEqual(body_policy.assessment(value, 'mm', True, regularity_required=True)['regularity_review'], value['regularity_review'])
        del value['regularity_review']
        with self.assertRaises(contracts.ContractError):
            body_policy.assessment(value, 'mm', True, regularity_required=True)

    def test_no_new_requirement_for_other_stages_or_old_runs(self):
        for stage in ('trellis', 'cleanup', 'solid'):
            schema = actions.schema(enable(fixtures.state_for(stage)), 'trellis', 'review_stage')
            self.assertNotIn('regularity_review', schema['properties']['body_assessment']['required'])
        state = fixtures.state_for()
        self.assertEqual(actions.validate(state, 'mm', 'review_stage', fixtures.review(state)), fixtures.review(state))

    def test_binding_tampering_is_detected(self):
        state = enable(fixtures.state_for())
        state.spec['workflow_convergence_v1'][policy.POLICY]['instructions_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Frozen'):
            actions.schema(state, 'mm', 'review_stage')

    def test_empty_reasoning_and_unknown_fields_are_not_accepted(self):
        for key, value in [('comparison', ' '), ('visible_basis', ''), ('unsupported_field', True)]:
            candidate = body()
            candidate['regularity_review'][key] = value
            with self.subTest(key=key), self.assertRaises(contracts.ContractError):
                policy.validate(candidate, True)

    def test_regeneration_requires_reason_not_a_dead_end(self):
        candidate = body('correct', match='deviates')
        candidate['repair_action'] = 'targeted_regeneration'
        with self.assertRaisesRegex(contracts.ContractError, 'unsuitable'):
            policy.validate(candidate, False)
        candidate['repair_reason'] = 'A measured nonplanar occluded profile cannot be represented by the current 2D adapter.'
        self.assertEqual(policy.validate(candidate, False)['decision'], 'correct')

    def test_binding_enables_new_runs_and_preserves_quality_and_budget(self):
        current = workflow_policy_v1.binding()
        self.assertEqual(current[policy.POLICY], policy.binding())
        self.assertIn('mm_regularity_review_v1.py', current['sources'])
        self.assertFalse(current['geometry_thresholds_changed'])
        self.assertFalse(current['generation_allowance_added'])


class RegularityControllerTests(unittest.TestCase):
    setUp = body_fixtures.BodyReviewTests.setUp
    produce = body_fixtures.BodyReviewTests.produce
    partner = body_fixtures.BodyReviewTests.partner

    def initialize(self):
        body_fixtures.BodyReviewTests.enable(self)
        enable(self.state)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        self.state.commit()
        self.produce()

    def test_backend_rejects_bypass_and_preserves_current_artifact(self):
        self.initialize()
        artifact = self.state.latest('mm')['artifact_hash']
        with self.assertRaises(contracts.ContractError):
            body_fixtures.BodyReviewTests.review(self)
        self.assertEqual(self.state.latest('mm')['status'], 'awaiting_review')
        self.assertEqual(self.state.latest('mm')['artifact_hash'], artifact)

    def test_rejection_offers_existing_CPU_repair_and_persists_reason(self):
        self.initialize()
        result = body_fixtures.BodyReviewTests.review(self, accepted=False, description=body('correct', match='deviates'))
        self.assertEqual(result['geometric_repair_option']['operation'], 'geometry_prior')
        self.assertFalse(result['geometric_repair_option']['consumes_GPU_generation_allowance'])
        reopened = body_policy.Controller(self.directory)
        self.assertEqual(reopened.state.latest('mm')['body_assessment']['regularity_review']['decision'], 'correct')
        self.assertEqual(len(reopened.state.data['attempts']), 1)

    def test_global_cannot_silently_omit_regularities_after_MM_pass(self):
        self.initialize()
        body_fixtures.BodyReviewTests.review(self, description=body())
        with self.assertRaises(contracts.ContractError):
            body_fixtures.BodyReviewTests.handoff(self)
        self.assertEqual(self.state.data['pending']['stage'], 'mm')
        result = self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Independent visible-A and current-MM comparison supports retaining this result.',
            body_assessment=body(), partner_review=self.partner()))
        self.assertEqual(result['next_role'], 'trellis')
        self.assertEqual(self.state.data['body_handoff_reviews'][-1]['assessment']['regularity_review']['decision'], 'keep')

    def test_MM_context_contains_decision_contract_without_raw_B(self):
        self.initialize()
        messages = self.controller.snapshot('mm')
        content = json.dumps(messages)
        self.assertIn('mm_regularity_review', content)
        self.assertIn('symmetric rounded-end continuation', content)
        contexts = [json.loads(item['text']) for message in messages if isinstance(message.get('content'), list)
            for item in message['content'] if item.get('type') == 'input_text' and item['text'].startswith('{')]
        self.assertFalse(any('global_partner_evidence' in context for context in contexts))
        binding = self.state.spec.pop('workflow_convergence_v1')
        try:
            baseline = self.controller.snapshot('mm')
        finally:
            self.state.spec['workflow_convergence_v1'] = binding
        def images(snapshot):
            return [item for message in snapshot if isinstance(message.get('content'), list)
                for item in message['content'] if item.get('type') == 'input_image']
        self.assertEqual(images(messages), images(baseline))
