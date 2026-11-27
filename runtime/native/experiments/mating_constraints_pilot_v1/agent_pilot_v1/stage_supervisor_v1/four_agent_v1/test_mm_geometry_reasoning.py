import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from common import HERE, ROLES, copy_tree, digest, manifest, read, save, verify
from memory_store import RoleMemory
from mm_geometry_reasoning import PRIOR, SCHEMA, evaluate, inspect
from runtime import Backend, Controller
from state import State
from tools.geometry_primitives import ellipse_mask, polygon_mask


def rectangle():
    proposal = dict(schema=SCHEMA, hypothesis='Visible opposite straight boundaries suggest a uniform rectangle; missing right extent is a hypothesis.',
        uncertainties=['Hidden endpoint is not confirmed from this synthetic observation.'],
        primitives=[dict(id='face', kind='polygon', vertices=[[30., 35.], [210., 35.], [210., 145.], [30., 145.]], color=[160, 90, 30])],
        constraints=[dict(kind='parallel', first=['face', 0], second=['face', 2]),
            dict(kind='equal_length', first=['face', 1], second=['face', 3])],
        evidence_edges=[dict(primitive='face', edge=0, reason='Visible horizontal top boundary'),
            dict(primitive='face', edge=3, reason='Visible vertical left boundary')], evidence_curves=[])
    image = np.full((180, 250, 3), 255, dtype=np.uint8)
    image[polygon_mask(image.shape[:2], proposal['primitives'][0]['vertices'])] = [160, 90, 30]
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[15:165, 155:240] = True
    visible = (image.min(2) < 245) & ~mask
    observed = image.copy()
    observed[mask] = 160
    baseline = observed.copy()
    baseline[mask] = 255
    return proposal, (observed, mask, visible, baseline)


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / 'run'

    def fixture(self, enabled=True):
        proposal, values = rectangle()
        observed, mask, visible, baseline = values
        inputs = self.directory / 'input_A'
        inputs.mkdir(parents=True)
        (self.directory / 'input_B').mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.fromarray(observed).save(inputs / name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(inputs / 'occluder_mask.png')
        Image.fromarray(visible.astype(np.uint8) * 255).save(inputs / 'A_visible_mask.png')
        save(inputs / 'camera.json', dict(projection='orthographic'))
        save(inputs / 'observation.json', dict(crop_xyxy=[0, 0, 250, 180]))
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.directory / 'memory/global/cross_role_index.json', [])
        state = State.create(self.directory, dict(case_id='synthetic_geometry', attachment_type='synthetic_shape',
            intent='Complete observed A', imports={}, generation_authorized=False,
            mm_geometry_prior_v1=True, mm_geometry_reasoning_v1=enabled))
        save(self.directory / 'inputs.json', dict(A=manifest(inputs), B={}))
        backend = Backend(state)
        source = state.begin('mm', 'mm', 'import')
        root = backend.prepare(source)
        output = root / 'outputs/mm'
        output.mkdir()
        Image.fromarray(baseline).save(output / 'A_completed.png')
        Image.fromarray(np.dstack([baseline, (baseline.min(2) < 245).astype(np.uint8) * 255])).save(output / 'A_completed_rgba.png')
        Image.fromarray(baseline).resize((1024, 1024)).save(output / 'output_native.png')
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / 'edit_mask.png')
        (output / 'prompt.txt').write_text('Synthetic historical baseline')
        state.produced(source, dict(hard_pass=True, media=[]), manifest(root))
        state.review('mm', 'mm', source['artifact_hash'], dict(body_consistency=False, target_intent=False), 'Uncompleted hidden region', ['visible_geometry'])
        controller = Controller(self.directory)
        controller.execute('mm', 'retrieve_methods', dict(symptoms=['visible_geometry']))
        return controller, source, proposal

    def correct(self, controller, source, proposal, code=None):
        if code is None:
            code = 'from pathlib import Path\nPath("/work/proposal.json").write_text(' + repr(json.dumps(proposal)) + ')\n'
        plan = dict(cause=proposal['hypothesis'], change='Compose observed-color primitives under explicit parallel/equal-length relations',
            expected_check='Independent visible fit and relations, then MM review; no proof of hidden shape', evidence_ids=[source['id']])
        return controller.execute('mm', 'execute_stage', dict(stage='mm', operation='geometry_prior', parameters=dict(prior=PRIOR), plan=plan, code=code))

    def test_visible_lock_and_hidden_input_independence(self):
        proposal, values = rectangle()
        first, candidate = evaluate(proposal, values)
        self.assertTrue(first['applicable'], first)
        observed, mask, visible, baseline = values
        observed[mask] = [5, 11, 37]
        baseline[:] = 19
        second, changed = evaluate(proposal, values)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(candidate, changed)
        np.testing.assert_array_equal(candidate[~mask], observed[~mask])

    def test_curved_ring_composition_not_shape_specific(self):
        proposal, _ = rectangle()
        proposal['primitives'] = [dict(id='outer', kind='ellipse', center=[125, 90], axes=[[90, 0], [0, 60]], color=[160, 90, 30]),
            dict(id='inner', kind='ellipse', center=[125, 90], axes=[[55, 0], [0, 30]], color=[255, 255, 255])]
        proposal['constraints'] = [dict(kind='concentric', first='outer', second='inner')]
        proposal['evidence_edges'] = []
        proposal['evidence_curves'] = [dict(primitive=identity, reason='Visible curved boundary') for identity in ('outer', 'inner')]
        image = np.full((180, 250, 3), 255, dtype=np.uint8)
        for primitive in proposal['primitives']:
            image[ellipse_mask(image.shape[:2], primitive['center'], primitive['axes'])] = primitive['color']
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[:, 180:] = True
        visible = (image.min(2) < 245) & ~mask
        observed = image.copy()
        observed[mask] = 160
        evidence, candidate = evaluate(proposal, (observed, mask, visible, image))
        self.assertTrue(evidence['applicable'], evidence)
        np.testing.assert_array_equal(image, candidate)

    def test_unknown_fields_dimensions_relations_and_unobserved_color_rejected(self):
        proposal, values = rectangle()
        variants = []
        changed = copy.deepcopy(proposal)
        changed['threshold'] = .1
        variants.append(changed)
        changed = copy.deepcopy(proposal)
        changed['primitives'][0]['color'] = [1, 2, 3]
        variants.append(changed)
        changed = copy.deepcopy(proposal)
        changed['constraints'][0]['kind'] = 'trust_me'
        variants.append(changed)
        changed = copy.deepcopy(proposal)
        changed['constraints'][0]['second'] = changed['constraints'][0]['first']
        variants.append(changed)
        changed = copy.deepcopy(proposal)
        changed['primitives'][0]['vertices'][0][0] = float('nan')
        variants.append(changed)
        for changed in variants:
            with self.assertRaises(ValueError):
                evaluate(changed, values)

    def test_wrong_relations_visible_shape_and_unsupported_edges_fail(self):
        proposal, values = rectangle()
        proposal['primitives'][0]['vertices'][1][1] += 15
        evidence, _ = evaluate(proposal, values)
        self.assertFalse(evidence['applicable'])
        proposal, values = rectangle()
        proposal['evidence_edges'][0]['edge'] = 1
        evidence, _ = evaluate(proposal, values)
        self.assertFalse(evidence['checks']['visible_edge_support'])

    def test_real_sandbox_independent_inspection_memory_and_handoff(self):
        controller, source, proposal = self.fixture()
        original = dict(source['files'])
        result = self.correct(controller, source, proposal)
        attempt = controller.state.latest('mm')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['status'], 'awaiting_review')
        self.assertFalse(controller.state.data['handoffs'])
        verify(controller.backend.root(source), original)
        root = controller.backend.root(attempt)
        self.assertFalse((root / 'geometry_reasoning_inputs/inputs/B_full.ply').exists())
        experience = controller.state.data['experiences'][-1]
        detail = RoleMemory(self.directory / 'memory', 'mm').detail(experience['id'])
        self.assertIn('code', detail)
        self.assertFalse(detail['executable'])
        self.assertFalse(controller.certifiable_experience(experience))
        controller.execute('mm', 'review_stage', dict(stage='mm', token=attempt['artifact_hash'],
            verdicts=dict(body_consistency=True, target_intent=True), reason='Synthetic candidate reviewed; hidden extent uncertain', symptoms=[]))
        self.assertEqual(controller.state.role(), 'global')
        with self.assertRaises(ValueError):
            controller.state.begin('trellis', 'trellis', 'default')
        self.assertEqual(RoleMemory(self.directory / 'memory', 'mm').lookup(experience['id'])['maturity'], 'provisional')
        completed = np.array(Image.open(root / 'outputs/mm/A_completed.png'))
        completed[0, 0] = [0, 0, 0]
        Image.fromarray(completed).save(root / 'outputs/mm/A_completed.png')
        record = read(root / 'outputs/mm/geometry_prior/result.json')
        receipt = inspect(root, record['source'], (root / 'outputs/mm/geometry_prior/program.py').read_text())
        self.assertFalse(receipt['hard_pass'])

    def test_script_cannot_mount_private_inputs_or_submit_own_success(self):
        controller, source, proposal = self.fixture()
        code = 'from pathlib import Path\nPath("/input/inputs/B_full.ply").read_bytes()\n'
        result = self.correct(controller, source, proposal, code)
        attempt = controller.state.latest('mm')
        self.assertFalse(result['hard_pass'])
        self.assertEqual(digest(controller.backend.root(attempt) / 'outputs/mm/A_completed.png'),
            digest(controller.backend.root(source) / 'outputs/mm/A_completed.png'))
        record = read(controller.backend.root(attempt) / 'outputs/mm/geometry_prior/result.json')
        self.assertIn('Sandbox failed', record['prediction']['reason'])

    def test_frozen_proposal_import_is_independently_reinspected(self):
        controller, source, proposal = self.fixture()
        self.assertTrue(self.correct(controller, source, proposal)['hard_pass'])
        attempt = controller.state.latest('mm')
        source_root = controller.backend.root(attempt)
        destination = self.directory.parent / 'imported'
        copy_tree(self.directory / 'input_A', destination / 'input_A')
        copy_tree(self.directory / 'memory', destination / 'memory')
        (destination / 'input_B').mkdir()
        imported = {name: value for name, value in attempt['files'].items() if name.startswith('outputs/mm/')}
        spec = dict(controller.state.spec, imports=dict(mm=dict(root=str(source_root), files=imported)))
        state = State.create(destination, spec)
        save(destination / 'inputs.json', dict(A=manifest(destination / 'input_A'), B={}))
        result = Backend(state).execute('mm', 'mm', 'import')
        self.assertTrue(result['hard_pass'], state.latest('mm')['receipt'])

    def test_old_runs_and_other_roles_cannot_enable_new_script(self):
        controller, source, proposal = self.fixture(enabled=False)
        with self.assertRaises(PermissionError):
            self.correct(controller, source, proposal)
        with self.assertRaises(PermissionError):
            controller.backend.execute('assembly', 'mm', 'geometry_prior', dict(prior=PRIOR), code='pass')
        snapshot = json.loads(controller.snapshot('mm')[1]['content'][0]['text'])
        self.assertNotIn('mm_geometry_reasoning_contract', snapshot)

    def test_changed_script_restarts_original_and_preserves_failed_trial(self):
        controller, original, proposal = self.fixture()
        failed_code = 'raise ValueError("insufficient initial hypothesis")\n'
        self.correct(controller, original, proposal, failed_code)
        failed = controller.state.latest('mm')
        failed_files = dict(failed['files'])
        controller.execute('mm', 'review_stage', dict(stage='mm', token=failed['artifact_hash'],
            verdicts=dict(body_consistency=False, target_intent=False), reason='Script failed; retain source', symptoms=['visible_geometry']))
        controller.execute('mm', 'retrieve_methods', dict(symptoms=['visible_geometry']))
        with self.assertRaisesRegex(ValueError, 'Unchanged geometric code'):
            self.correct(controller, failed, proposal, failed_code)
        result = self.correct(controller, failed, proposal)
        self.assertTrue(result['hard_pass'], controller.state.latest('mm')['receipt'])
        current = controller.state.latest('mm')
        self.assertEqual(current['geometry_prior_source']['attempt'], original['id'])
        verify(controller.backend.root(failed), failed_files)

    def test_demo_rejects_generation_other_roles_and_publication(self):
        from ops.run_mm_geometry_demo import MMGeometryController
        controller, source, proposal = self.fixture()
        demonstration = MMGeometryController(self.directory)
        with self.assertRaises(PermissionError):
            demonstration.execute('mm', 'execute_stage', dict(stage='mm', operation='default', parameters=dict(prompt='complete')))
        with self.assertRaises(PermissionError):
            demonstration.execute('trellis', 'execute_stage', dict(stage='trellis', operation='default'))
        with self.assertRaises(PermissionError):
            demonstration.execute('global', 'approve_handoff', dict(accepted=True))
        self.assertIsNone(demonstration.publish_experience())

    def test_enabled_runs_cannot_bypass_with_novel_raster(self):
        controller, source, proposal = self.fixture()
        with self.assertRaises(PermissionError):
            controller.backend.execute('mm', 'mm', 'novel', code='pass', plan=dict(cause='visible', change='raster', expected_check='pixels', evidence_ids=[source['id']]))
        snapshot = json.loads(controller.snapshot('mm')[1]['content'][0]['text'])
        self.assertEqual(snapshot['mm_geometry_reasoning_contract']['parameters']['prior'], PRIOR)


if __name__ == '__main__':
    unittest.main(verbosity=2)
