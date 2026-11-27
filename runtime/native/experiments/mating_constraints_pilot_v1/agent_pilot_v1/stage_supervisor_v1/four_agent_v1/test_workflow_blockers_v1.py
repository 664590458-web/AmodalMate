from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import digest, manifest, object_hash, read, save
import workflow_actions_v1 as actions
import workflow_contracts_v1 as contracts
import workflow_inspection_v1 as inspection
import workflow_recovery_v1 as recovery
import test_workflow_runtime_v1 as fixture
from test_workflow_contracts_v1 import state_for


def region():
    return dict(coordinate_frame='A_native_mm', model_hash='current',
        reason='Current supported section needs an interface adjustment.', evidence_ids=['diagnostic_000'],
        volumes=[dict(type='box', bounds_mm=[[-1, -1, -1], [1, 1, 1]])],
        repair_plan=dict(problem='Measured interface mismatch.', cause='Measured section dimensions differ.',
            change='Adapt the supported section.', preserve=['Recognizable main body'],
            expected_benefit='Improve current interface fit.', risks='Unobserved details stay uncertain.',
            validation=['Check current interface dimensions'], exit_condition='Return to review if support is lost.',
            execution=dict(operation='novel', code='print("proposal only")', reuse_diagnostics=[])))


class ContractTests(unittest.TestCase):
    def state(self):
        state = state_for('repair', status='rejected')
        original = state.latest
        state.latest = lambda stage: dict(status='accepted') if stage == 'solid' else original(stage)
        state.data['handoffs']['trellis'] = 'current'
        return state

    def test_repair_nested_contract_matches_exact_execution_routes(self):
        state = self.state()
        self.assertEqual(actions.validate(state, 'assembly', 'propose_region', dict(proposal=region())), dict(proposal=region()))
        for execution in (dict(operation='default', parameters=dict(repair_operation='identity')),
                dict(operation='restore', version_id='version_000')):
            value = region()
            value['repair_plan']['execution'] = execution
            actions.validate(state, 'assembly', 'propose_region', dict(proposal=value))
        for field, invalid in [('validation', 'Check fit'), ('preserve', []),
                ('execution', 'execute the program'), ('execution', dict(operation='novel', code='pass'))]:
            with self.subTest(field=field, invalid=invalid):
                value = region()
                value['repair_plan'][field] = invalid
                with self.assertRaises(contracts.ContractError):
                    actions.validate(state, 'assembly', 'propose_region', dict(proposal=value))

    def test_sphere_and_box_shapes_reject_before_geometry_execution(self):
        state = self.state()
        for volume in (dict(type='box', bounds_mm=[[0, 0], [1, 1]]),
                dict(type='box', bounds_mm=[[0, 1, 0], [1, 0, 1]]),
                dict(type='sphere', center_mm=[0, 0, 0], radius_mm=0),
                dict(type='sphere', center_mm=[0, 0, 0], radius_mm=float('nan'))):
            value = region()
            value['volumes'] = [volume]
            with self.assertRaises(contracts.ContractError):
                    actions.validate(state, 'assembly', 'propose_region', dict(proposal=value))

    def test_repair_text_and_program_limits_match_backend_not_stricter_defaults(self):
        value = region()
        value['repair_plan']['cause'] = 'x' * 400
        value['repair_plan']['execution']['code'] = 'print("current input")\n' * 2000
        actions.validate(self.state(), 'assembly', 'propose_region', dict(proposal=value))
        value['repair_plan']['cause'] += 'x'
        with self.assertRaises(contracts.ContractError):
            actions.validate(self.state(), 'assembly', 'propose_region', dict(proposal=value))
        value = region()
        value['repair_plan']['validation'] = ['Measure current fit', ' Measure current fit ']
        with self.assertRaises(contracts.ContractError):
            actions.validate(self.state(), 'assembly', 'propose_region', dict(proposal=value))

    def test_registration_is_not_advertised_before_candidates_are_accepted(self):
        state = state_for('candidates', status='rejected')
        schema = actions.schema(state, 'assembly', 'execute_stage')
        self.assertNotIn('register_acceptance', schema['properties']['operation']['enum'])
        with self.assertRaisesRegex(contracts.ContractError, 'operation'):
            actions.validate(state, 'assembly', 'execute_stage',
                dict(stage='candidates', operation='register_acceptance', parameters=dict(evidence_token=None)))

    def test_upstream_feedback_cannot_masquerade_as_joint_feedback(self):
        state = state_for('solid', status='rejected')
        self.assertNotIn('downstream_feedback', actions.schema(state, 'trellis', 'escalate')['properties'])

    def test_candidate_review_requires_produced_artifact_not_global_token(self):
        from workflow_context_v1 import review_lifecycle
        state = state_for('candidates', status='rejected')
        for role in ('assembly', 'global'):
            guidance = review_lifecycle(state, role)
            self.assertFalse(guidance['review_ready'])
            self.assertIn('not a prerequisite', guidance['candidate_rule'])
            self.assertFalse(guidance['automatic_acceptance'])
        self.assertIsNone(review_lifecycle(state, 'mm'))
        state = state_for('candidates', status='awaiting_review')
        self.assertTrue(review_lifecycle(state, 'assembly')['review_ready'])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.base = fixture.RuntimeTests(methodName='runTest')
        self.base.workflow_settings = {}
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.controller, self.state, self.directory = self.base.controller, self.base.state, self.base.directory

    def test_real_dispatch_repair_shape_errors_do_not_exhaust_geometry_progress(self):
        self.base.fixture.seed()
        self.state.data['repair_requested'] = True
        self.state.data.update(stalled_actions=3, no_progress_escalated=False)
        self.state.commit()
        self.assertEqual(self.state.next_stage(), 'repair')
        baseline = copy.deepcopy(self.state.data['current'])
        for index, field in enumerate(('validation', 'execution', 'preserve')):
            value = region()
            value['repair_plan'][field] = 'invalid free text'
            transaction = dict(id=len(self.state.data['transactions']), role='assembly', status='reserved')
            self.state.data['transactions'].append(transaction)
            self.controller.dispatch(transaction, dict(action='propose_region', arguments=dict(proposal=value), before=self.state.scope()))
            self.assertEqual(transaction['result']['category'], 'action_contract')
            self.assertEqual(self.state.data['stalled_actions'], 3)
            self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(self.state.data['current'], baseline)

    def test_valid_region_contract_reaches_real_preflight_but_still_requires_global_review(self):
        self.base.fixture.seed()
        self.state.data['repair_requested'] = True
        self.state.commit()
        proposal = region()
        proposal.update(model_hash=self.controller.backend.model_hash(),
            evidence_ids=[self.state.latest('candidates')['id']],
            volumes=[dict(type='box', bounds_mm=[[-14, -8, -7], [14, 8, 7]])])
        proposal['repair_plan']['execution'] = dict(operation='default', parameters=dict(repair_operation='identity'))
        root = self.controller.backend.latest_root('repair')
        before = manifest(root)
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        self.assertEqual(result.get('next_action'), 'global_review_region', result)
        self.assertEqual(result['region']['status'], 'awaiting_global_review')
        self.assertEqual(manifest(root), before)
        self.assertEqual(self.state.data['pending']['kind'], 'region')
        self.assertIsNone(self.state.latest('repair'))

    def test_missing_acceptance_token_has_actionable_phase_not_infrastructure_error(self):
        self.base.fixture.seed()
        candidate_id = self.state.data['current']['candidates']
        self.state.data['current']['candidates'] = None
        self.state.commit()
        import authored_acceptance_v1 as authored
        messages = authored.Controller.snapshot(self.controller, 'assembly')
        body = next(json.loads(item['text'])['authored_acceptance'] for item in messages[1]['content']
            if item.get('type') == 'input_text' and '"authored_acceptance"' in item.get('text', '')
            and 'authored_acceptance' in json.loads(item['text']))
        self.assertIsNone(body['evidence_token'])
        self.assertEqual(body['registration_status'], 'not_yet_required')
        self.assertFalse(body['registration_available'])
        self.state.data['current']['candidates'] = candidate_id
        self.state.commit()
        messages = authored.Controller.snapshot(self.controller, 'assembly')
        bodies = [json.loads(item['text']) for item in messages[1]['content'] if item.get('type') == 'input_text']
        current = next(item['authored_acceptance'] for item in bodies if 'authored_acceptance' in item)
        self.assertTrue(current['registration_available'])
        self.assertTrue(current['evidence_token'])

    def test_readonly_views_run_in_worker_preserve_meshes_and_deliver_current_images(self):
        self.base.fixture.seed()
        root = self.controller.backend.latest_root(self.state.next_stage())
        before = manifest(root)
        result = self.controller.execute('assembly', 'render_views', dict(stages=['solid'], views=['front', 'side']))
        self.assertEqual(result['status'], 'completed', result)
        self.assertFalse(result['findings']['geometry_changed'])
        self.assertFalse(result['findings']['B_read'])
        self.assertEqual(manifest(root), before)
        from workflow_evidence_v1 import resolve_image
        record = self.state.data['diagnostics'][-1]
        for name in result['findings']['media']:
            self.assertTrue(resolve_image(self.state, record, name).is_file())
        self.assertNotEqual(self.state.data['status'], 'complete')
        with self.assertRaises(PermissionError):
            self.controller.execute('mm', 'render_views', dict(stages=['solid'], views=['front']))

    def test_completed_but_unreviewed_inspector_failure_has_safe_readonly_retry(self):
        self.base.fixture.seed()
        previous = self.state.latest('trellis')
        root = self.controller.backend.root(previous)
        save(root / 'worker_result.json', dict(completed=True))
        job = root.parents[2] / 'inspection_job.json'
        save(job, dict(root=str(root), phase='inspect', stage='trellis'))
        worker = self.directory / 'unattended/workers/inspection.json'
        save(worker, dict(root=str(root), phase='inspect', state='failed', job=str(job), job_sha256=digest(job)))
        previous.update(status='awaiting_review', files=manifest(root), receipt=dict(hard_pass=False,
            evidence=dict(category='worker_timeout', worker_record=str(worker))))
        for stage in ('cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly'):
            self.state.data['current'][stage] = None
        self.state.commit()
        self.assertTrue(inspection.option(self.state, 'trellis')['available'])
        self.assertIn('reinspect_stage', actions.available(self.state, 'trellis'))
        self.assertNotIn('execute_stage', actions.available(self.state, 'trellis'))
        plan = dict(cause='Independent inspector timed out after generation completed.',
            change='Run only fresh independent inspection of the unchanged output.',
            expected_check='Inspect retained output and then review actual evidence.', evidence_ids=[previous['id']])
        before = copy.deepcopy(previous)
        attempt = self.state.begin('trellis', 'trellis', 'reinspect', plan)
        self.assertEqual(previous, before)
        self.assertEqual(attempt['operation'], 'reinspect')
        self.assertEqual(attempt['status'], 'running')
        self.assertFalse(previous['receipt']['hard_pass'])

    def test_actual_controller_reinspects_unreviewed_solid_without_regeneration(self):
        self.base.fixture.seed()
        self.state.data['current']['candidates'] = None
        self.state.data['pending'] = None
        source = self.state.latest('solid')
        from common import STAGES
        source['dependencies'] = {stage: self.state.data['current'][stage] for stage in STAGES[:STAGES.index('solid')]}
        root = self.controller.backend.root(source)
        save(root / 'worker_result.json', dict(completed=True))
        save(root / 'outputs/solid_repair_final/repair.json', dict(method='completed fixture'))
        job = root.parents[2] / 'inspection_job.json'
        save(job, dict(root=str(root), phase='inspect', stage='solid'))
        worker = self.directory / 'unattended/workers/inspection.json'
        save(worker, dict(root=str(root), phase='inspect', state='failed', job=str(job), job_sha256=digest(job)))
        source.update(status='awaiting_review', files=manifest(root), artifact_hash=object_hash(manifest(root)),
            receipt=dict(hard_pass=False, evidence=dict(category='worker_timeout', worker_record=str(worker))))
        self.state.commit()
        before, source_before = manifest(root), copy.deepcopy(source)
        result = self.controller.execute('trellis', 'reinspect_stage', dict(stage='solid', plan=dict(
            cause='Independent inspector timed out after the solid output completed.',
            change='Run only fresh independent inspection without modifying the retained mesh.',
            expected_check='Current inspection receipt and fresh specialist review.', evidence_ids=[source['id']])))
        self.assertTrue(result['hard_pass'], self.state.latest('solid')['receipt'])
        current = self.state.latest('solid')
        self.assertEqual(current['operation'], 'reinspect')
        self.assertEqual(current['status'], 'awaiting_review')
        self.assertEqual(current['inspection_source_attempt'], source['id'])
        self.assertEqual(manifest(root), before)
        self.assertEqual(source, source_before)
        self.assertEqual(digest(root / 'outputs/solid_repair_final/raw.npz'),
            digest(self.controller.backend.root(current) / 'outputs/solid_repair_final/raw.npz'))
        records = [read(path) for path in (self.directory / 'unattended/workers').glob('*.json')
            if path != worker]
        self.assertTrue(records)
        self.assertTrue(all(record['phase'] == 'inspect' and not record['generation'] for record in records))
        self.assertNotEqual(self.state.data['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
