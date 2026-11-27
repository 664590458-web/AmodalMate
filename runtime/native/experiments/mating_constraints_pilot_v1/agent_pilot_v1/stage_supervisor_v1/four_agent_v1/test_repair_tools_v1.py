import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from common import HERE, STAGES, copy_tree, digest, manifest, object_hash, read, save
import collaboration
import mm_geometry_reasoning as legacy
import mm_local_geometry_v1 as local
import region_evidence_v1 as refs
import repair_tools_v1 as policy
import test_body_repair_guidance_v1 as body_fixture
import test_collaboration as region_fixture
import test_mm_geometry_reasoning as mm_fixture
from tools.geometry_primitives import ellipse_mask, polygon_mask


def local_rectangle():
    proposal, values = mm_fixture.rectangle()
    proposal['schema'] = local.SCHEMA
    proposal['edit_polygon'] = [[150, 20], [230, 20], [230, 160], [150, 160]]
    proposal['primitives'][0]['observed_colors'] = [proposal['primitives'][0]['color']]
    return proposal, values


def shaded_face():
    shape = (220, 260)
    image = np.full((*shape, 3), 255, dtype=np.uint8)
    outer = ellipse_mask(shape, [110, 100], [[80, 0], [0, 65]])
    face = ellipse_mask(shape, [110, 100], [[70, 0], [0, 55]])
    image[outer] = [20, 40, 60]
    colors = [[110 + index*3, 60 + index*2, 30 + index] for index in range(16)]
    rows, columns = np.indices(shape)
    for index, color in enumerate(colors):
        image[face & (rows % 16 == index)] = color
    mask = (columns >= 135) & (rows > 20) & (rows < 185)
    observed = image.copy()
    observed[mask] = 160
    visible = (image.min(2) < 245) & ~mask
    baseline = image.copy()
    baseline[face & mask] = 255
    baseline[55:65, 230:240] = [77, 88, 99]
    proposal = dict(schema=local.SCHEMA, hypothesis='Observed elliptical face has a local missing continuation; rim is separate.',
        uncertainties=['Hidden topology and exact depth remain unknown.'],
        edit_polygon=[[25, 30], [200, 30], [200, 170], [25, 170]],
        primitives=[dict(id='face', kind='ellipse', center=[110, 100], axes=[[70, 0], [0, 55]],
            color=colors[-1], observed_colors=colors)], constraints=[], evidence_edges=[],
        evidence_curves=[dict(primitive='face', reason='Visible material boundary against a differently colored rim')])
    return proposal, (observed, mask, visible, baseline)


class LocalGeometryTests(unittest.TestCase):
    def test_multicolor_part_does_not_require_global_palette_or_rim_reconstruction(self):
        proposal, values = shaded_face()
        result, candidate = local.evaluate(proposal, values)
        self.assertTrue(result['applicable'], result)
        self.assertEqual(result['parts'][0]['iou'], 1.)
        self.assertTrue(np.array_equal(candidate[~values[1]], values[0][~values[1]]))
        self.assertTrue(np.array_equal(candidate[55:65, 230:240], values[3][55:65, 230:240]))
        face = ellipse_mask(values[1].shape, [110, 100], [[70, 0], [0, 55]])
        self.assertTrue(np.array_equal(candidate[values[1] & ~face], values[3][values[1] & ~face]))
        self.assertFalse(result['hidden_shape_proven'])

    def test_rectangle_support_and_relations(self):
        proposal, values = local_rectangle()
        result, candidate = local.evaluate(proposal, values)
        self.assertTrue(result['applicable'], result)
        self.assertFalse(np.array_equal(candidate, values[3]))

    def test_unobserved_paint_and_group_color_rejected(self):
        for field in ('color', 'observed_colors'):
            proposal, values = shaded_face()
            proposal['primitives'][0][field] = [1, 2, 3] if field == 'color' else [[1, 2, 3]]
            with self.assertRaisesRegex(ValueError, 'LOCAL_COLOR'):
                local.evaluate(proposal, values)

    def test_raw_geometry_misfit_is_not_hidden_by_visible_paste(self):
        proposal, values = shaded_face()
        proposal['primitives'][0]['axes'][0][0] = 95
        result, candidate = local.evaluate(proposal, values)
        self.assertFalse(result['applicable'])
        self.assertTrue(np.array_equal(candidate[~values[1]], values[0][~values[1]]))

    def test_observed_aperture_cannot_be_filled_by_solid_part(self):
        proposal, values = shaded_face()
        observed, mask, visible, baseline = values
        observed[75:110, 80:110] = 255
        visible[75:110, 80:110] = False
        result, _ = local.evaluate(proposal, (observed, mask, visible, baseline))
        self.assertFalse(result['applicable'])

    def test_tiny_visible_arc_is_insufficient(self):
        proposal, values = shaded_face()
        observed, mask, visible, baseline = values
        mask[:] = True
        mask[45:80, 95:115] = False
        visible &= ~mask
        result, _ = local.evaluate(proposal, (observed, mask, visible, baseline))
        self.assertFalse(result['applicable'])

    def test_explicit_supported_hole_composition(self):
        proposal, values = shaded_face()
        observed, mask, visible, baseline = values
        hole = ellipse_mask(mask.shape, [110, 100], [[25, 0], [0, 20]])
        observed[hole & ~mask] = 255
        visible[hole] = False
        proposal['primitives'].append(dict(id='hole', kind='ellipse', center=[110, 100], axes=[[25, 0], [0, 20]],
            color=[255, 255, 255], observed_colors=[[255, 255, 255]]))
        proposal['constraints'] = [dict(kind='concentric', first='face', second='hole')]
        proposal['evidence_curves'].append(dict(primitive='hole', reason='Explicit visible white opening boundary'))
        result, _ = local.evaluate(proposal, values)
        self.assertTrue(result['applicable'], result)
        proposal['primitives'].pop()
        proposal['constraints'] = []
        proposal['evidence_curves'].pop()
        self.assertFalse(local.evaluate(proposal, values)[0]['applicable'])

    def test_cannot_hide_aperture_by_color_group_or_unsupported_white_layer(self):
        proposal, values = shaded_face()
        proposal['primitives'][0]['observed_colors'].append([255, 255, 255])
        with self.assertRaisesRegex(ValueError, 'never merge material'):
            local.evaluate(proposal, values)
        proposal, values = shaded_face()
        proposal['primitives'].append(dict(id='hole', kind='ellipse', center=[110, 100], axes=[[25, 0], [0, 20]],
            color=[255, 255, 255], observed_colors=[[255, 255, 255]]))
        proposal['evidence_curves'].append(dict(primitive='hole', reason='Hypothesized hole without observed white support'))
        with self.assertRaisesRegex(ValueError, 'unobserved color'):
            local.evaluate(proposal, values)

    def test_no_caller_support_window_threshold_or_unknown_shape(self):
        for key in ('support_region', 'threshold'):
            proposal, values = shaded_face()
            proposal[key] = 1
            with self.assertRaisesRegex(ValueError, 'LOCAL_SCHEMA'):
                local.evaluate(proposal, values)
        proposal, values = shaded_face()
        proposal['primitives'][0]['kind'] = 'free_image'
        with self.assertRaisesRegex(ValueError, 'LOCAL_CAPABILITY'):
            local.evaluate(proposal, values)

    def test_polygon_cannot_drop_relations_or_reuse_support(self):
        proposal, values = local_rectangle()
        proposal['constraints'] = []
        with self.assertRaisesRegex(ValueError, 'LOCAL_RELATION'):
            local.evaluate(proposal, values)
        proposal, values = local_rectangle()
        proposal['evidence_edges'][1] = copy.deepcopy(proposal['evidence_edges'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            local.evaluate(proposal, values)

    def test_masked_observation_is_not_evidence(self):
        proposal, values = shaded_face()
        first, candidate = local.evaluate(proposal, values)
        changed = tuple(value.copy() for value in values)
        changed[0][changed[1]] = [255, 0, 255]
        second, other = local.evaluate(proposal, changed)
        self.assertEqual(first, second)
        self.assertTrue(np.array_equal(candidate, other))

    def test_legacy_evaluator_remains_unchanged(self):
        proposal, values = mm_fixture.rectangle()
        self.assertTrue(legacy.evaluate(proposal, values)[0]['applicable'])
        proposal, values = local_rectangle()
        with self.assertRaises(ValueError):
            legacy.evaluate(proposal, values)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.fixture = mm_fixture.ReasoningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.controller, self.source, _ = self.fixture.fixture()
        state = self.controller.state
        state.spec[policy.POLICY] = policy.policy_binding()
        save(state.directory / 'spec.json', state.spec)
        state.data['spec_hash'] = object_hash(state.spec)
        state.commit()
        self.controller.backend.__class__ = type('TestBackend', (policy.BackendMixin, self.controller.backend.__class__), {})

    def test_real_sandbox_separate_inspection_and_tamper(self):
        proposal, _ = local_rectangle()
        result = self.fixture.correct(self.controller, self.source, proposal)
        attempt = self.controller.state.latest('mm')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['status'], 'awaiting_review')
        root = self.controller.backend.root(attempt)
        self.assertFalse((root / 'geometry_reasoning_inputs/inputs/B_full.ply').exists())
        execute_job = read(root.parents[2] / 'worker_job.json')
        inspect_job = read(root.parents[2] / 'inspection_job.json')
        self.assertEqual(execute_job['phase'], 'execute')
        self.assertEqual(inspect_job['phase'], 'inspect')
        self.assertEqual(execute_job[policy.POLICY], policy.policy_binding())
        record = read(root / 'outputs/mm/geometry_prior/result.json')
        self.assertEqual(record['prediction']['schema'], local.SCHEMA)
        image = np.array(Image.open(root / 'outputs/mm/A_completed.png'))
        image[0, 0] = 0
        Image.fromarray(image).save(root / 'outputs/mm/A_completed.png')
        with patch.object(legacy, 'evaluate', local.evaluate):
            inspected = legacy.inspect(root, record['source'], (root / 'outputs/mm/geometry_prior/program.py').read_text())
        self.assertFalse(inspected['hard_pass'])

    def test_missing_output_is_actionable_and_does_not_pass(self):
        proposal, _ = local_rectangle()
        result = self.fixture.correct(self.controller, self.source, proposal, code='print("No proposal produced")\n')
        self.assertFalse(result['hard_pass'])
        root = self.controller.backend.root(self.controller.state.latest('mm'))
        self.assertIn('GEOMETRY_PROPOSAL_OUTPUT', read(root / 'outputs/mm/geometry_prior/result.json')['prediction']['reason'])

    def test_worker_rejects_changed_spec(self):
        import repair_tools_worker_v1 as worker
        with self.assertRaises(ValueError):
            worker.run(dict(run_directory=str(self.controller.state.directory), root=str(self.controller.state.directory / 'attempts/x'),
                stage='mm', run_spec_sha256='changed', **{policy.POLICY: policy.policy_binding()}))

    def test_multicolor_actual_worker(self):
        fixture = mm_fixture.ReasoningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with patch.object(mm_fixture, 'rectangle', shaded_face):
            controller, source, proposal = fixture.fixture()
        state = controller.state
        state.spec[policy.POLICY] = policy.policy_binding()
        save(state.directory / 'spec.json', state.spec)
        state.data['spec_hash'] = object_hash(state.spec)
        state.commit()
        controller.backend.__class__ = type('MulticolorBackend', (policy.BackendMixin, controller.backend.__class__), {})
        result = fixture.correct(controller, source, proposal)
        self.assertTrue(result['hard_pass'], state.latest('mm')['receipt'])


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = region_fixture.CollaborationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.accept_candidate()
        self.state, self.backend = self.fixture.state, self.fixture.backend
        self.state.spec[policy.POLICY] = policy.policy_binding()
        save(self.state.directory / 'spec.json', self.state.spec)
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        self.state.commit()
        self.fixture.controller.__class__ = type('ReferenceController', (policy.RepairToolsMixin, self.fixture.controller.__class__), {})
        self.failed = dict(id='repair_failed', stage='repair', owner='assembly', status='rejected',
            dependencies={stage: self.state.data['current'][stage] for stage in STAGES[:STAGES.index('repair')]},
            receipt=dict(hard_pass=False), review=dict(reason='Previous trial flattened the main body.'),
            artifact_hash='failed-artifact')
        root = self.backend.root(self.failed)
        copy_tree(self.backend.root(self.state.latest('candidates')) / 'outputs', root / 'outputs')
        save(root / 'inspection/receipt.json', self.failed['receipt'])
        self.failed['files'] = manifest(root)
        self.failed['artifact_hash'] = object_hash(self.failed['files'])
        self.state.data['attempts'].append(self.failed)
        self.state.commit()

    def proposal(self):
        result = self.fixture.proposal()
        result['failure_refs'] = [dict(id=self.failed['id'], artifact_hash=self.failed['artifact_hash'],
            reason='Avoid the broad planar truncation observed in this rejected trial.')]
        return result

    def validate(self, proposal):
        return refs.validate(proposal, self.state, self.backend, refs.current_ids(self.state))

    def test_current_evidence_with_failed_counterexample_is_valid(self):
        self.validate(self.proposal())

    def test_failure_alone_does_not_authorize_edit(self):
        proposal = self.proposal()
        proposal['evidence_ids'] = []
        with self.assertRaisesRegex(ValueError, 'nonempty_current'):
            self.validate(proposal)

    def test_failed_id_in_geometric_field_names_exact_error(self):
        proposal = self.proposal()
        proposal['evidence_ids'].append(self.failed['id'])
        with self.assertRaises(ValueError) as caught:
            self.validate(proposal)
        result = json.loads(str(caught.exception))
        self.assertEqual(result['rejected'][0]['id'], 'repair_failed')
        self.assertEqual(result['rejected'][0]['reason'], 'wrong_reference_type_use_failure_refs')

    def test_unknown_and_stale_diagnostics(self):
        self.state.data['diagnostics'].append(dict(id='diagnostic_old', status='completed', scope='old'))
        for identity, expected in [('absent', 'unknown_id'), ('diagnostic_old', 'stale_scope')]:
            proposal = self.proposal()
            proposal['evidence_ids'].append(identity)
            with self.assertRaisesRegex(ValueError, expected):
                self.validate(proposal)

    def test_wrong_hash_baseline_status_and_missing_artifact(self):
        for field, value, expected in [('artifact_hash', 'different', 'stale_artifact_hash'),
                ('status', 'accepted', 'not_reviewed_failed'), ('dependencies', {}, 'stale_baseline')]:
            before = copy.deepcopy(self.failed[field])
            proposal = self.proposal()
            self.failed[field] = value
            with self.assertRaisesRegex(ValueError, expected):
                self.validate(proposal)
            self.failed[field] = before
        (self.backend.root(self.failed) / 'inspection/receipt.json').unlink()
        with self.assertRaisesRegex(ValueError, 'unavailable_or_changed'):
            self.validate(self.proposal())

    def test_proposal_reaches_global_review_not_execution_and_contract_binds_refs(self):
        result = self.fixture.controller.execute('assembly', 'propose_region', dict(proposal=self.proposal()))
        region = result['region']
        self.assertEqual(region['status'], 'awaiting_global_review')
        self.assertEqual(region['failure_refs'][0]['id'], self.failed['id'])
        self.fixture.controller.execute('global', 'review_region', dict(region_id=region['region_id'], accepted=True,
            reason='Current support and counterexample justify a bounded identity trial.',
            plan_checks=dict(cause_supported=True, preservation_addressed=True, verification_executable=True)))
        approved = self.state.data['regions'][-1]
        with self.fixture.controller._reference_scope():
            collaboration.validate_plan(self.state, approved)
        self.assertTrue(self.fixture.execute_repair()['hard_pass'])
        with self.fixture.controller._reference_scope():
            approved['failure_refs'][0]['reason'] = 'Changed after approval'
            with self.assertRaisesRegex(ValueError, 'changed'):
                collaboration.validate_plan(self.state, approved)
        self.assertNotIn('failure_refs', str(refs.current_ids(self.state)))

    def test_scope_flag_is_not_automatically_relaxed(self):
        self.state.data['diagnostics'].append(dict(id='diagnostic_now', status='completed', scope=self.state.scope()))
        proposal = self.proposal()
        proposal['evidence_ids'].append('diagnostic_now')
        self.validate(proposal)
        self.state.latest('candidates')['artifact_hash'] = 'new-candidate-token'
        with self.assertRaisesRegex(ValueError, 'stale_scope'):
            self.validate(proposal)

    def test_nested_work_package_scope_does_not_double_hash_approval(self):
        proposal = self.proposal()
        with self.fixture.controller._reference_scope():
            single = collaboration.contract_hash(proposal)
            with self.fixture.controller._reference_scope():
                nested = collaboration.contract_hash(proposal)
        self.assertEqual(single, nested)
        self.assertNotEqual(single, collaboration.contract_hash(proposal))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.fixture = body_fixture.BodyReviewTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_new_run_initialization_role_context_and_old_policy_unchanged(self):
        before = body_fixture.policy.policy_binding()
        policy.initialize_repair_tools(lambda: self.fixture.directory)
        controller = policy.Controller(self.fixture.directory)
        self.assertNotIsInstance(controller.backend, policy.BackendMixin)
        self.assertEqual(before, body_fixture.policy.policy_binding())
        for role in ('mm', 'trellis', 'assembly', 'global'):
            messages = controller.snapshot(role)
            context = json.loads(messages[1]['content'][-1]['text'])
            self.assertEqual('region_evidence_contract' in context, role in ('assembly', 'global'))
            self.assertNotIn('local_geometry_contract', context)
            self.assertNotIn('local_visible_geometry_v1', messages[0]['content'])
            self.assertIn('visible_geometry_v1', messages[0]['content'])
        release = read(self.fixture.directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))

    def test_old_initialized_run_cannot_silently_upgrade(self):
        self.fixture.enable()
        before = digest(self.fixture.directory / 'spec.json')
        with self.assertRaises(ValueError):
            policy.initialize_repair_tools(lambda: self.fixture.directory)
        self.assertEqual(before, digest(self.fixture.directory / 'spec.json'))
        with self.assertRaises(ValueError):
            policy.Controller(self.fixture.directory)

    def test_new_entries_include_resident_backend_and_policy(self):
        from ops.serial_repair_tools_v1 import Controller as SerialController
        from serial_resident_v1 import Controller as ResidentController
        from ops.confirmed_repair_tools_v1 import LiveController
        self.assertTrue(issubclass(SerialController, policy.RepairToolsMixin))
        self.assertTrue(issubclass(SerialController, ResidentController))
        self.assertTrue(issubclass(LiveController, policy.Controller))

    def test_original_repair_removes_excess_and_fills_missing_material(self):
        proposal, values = mm_fixture.rectangle()
        observed, mask, visible, baseline = values
        baseline[mask] = [160, 90, 30]
        baseline[60:100, 175:195] = 255
        evidence, candidate = legacy.evaluate(proposal, values)
        self.assertTrue(evidence['applicable'], evidence)
        np.testing.assert_array_equal(candidate[~mask], observed[~mask])
        self.assertTrue(np.all(candidate[20:30, 175:195] == 255))
        self.assertTrue(np.all(candidate[60:100, 175:195] == [160, 90, 30]))

    def test_restored_controller_executes_original_worker(self):
        fixture = mm_fixture.ReasoningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        controller, source, proposal = fixture.fixture()
        state = controller.state
        state.spec[policy.POLICY] = policy.policy_binding()
        save(state.directory / 'spec.json', state.spec)
        state.data['spec_hash'] = object_hash(state.spec)
        state.commit()
        controller.__class__ = type('RestoredController', (policy.RepairToolsMixin, controller.__class__), {})
        result = fixture.correct(controller, source, proposal)
        self.assertTrue(result['hard_pass'], state.latest('mm')['receipt'])
        self.assertNotIsInstance(controller.backend, policy.BackendMixin)
        root = controller.backend.root(state.latest('mm'))
        for name in ('worker_job.json', 'inspection_job.json'):
            self.assertNotIn(policy.POLICY, read(root.parents[2] / name))

    def test_retired_trial_initializers_cannot_create_or_resume_runs(self):
        from ops import mm_local_repair_trial_v1, continue_mm_local_repair_trial_v1
        with self.assertRaisesRegex(RuntimeError, 'retired'):
            mm_local_repair_trial_v1.initialize(None, None, None, None, None)
        with self.assertRaisesRegex(RuntimeError, 'retired'):
            continue_mm_local_repair_trial_v1.initialize(None, None)


if __name__ == '__main__':
    unittest.main()
