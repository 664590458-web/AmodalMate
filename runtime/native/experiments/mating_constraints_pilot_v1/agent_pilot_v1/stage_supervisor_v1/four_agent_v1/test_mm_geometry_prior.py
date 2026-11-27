import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from common import CPU, HERE, PROJECT, ROLES, digest, manifest, read, save, verify
from generation_tracking import prepare_tracking
from mm_geometry_prior import PRIOR, infer, inspect
from parameter_contract import validate_parameters
from runtime import Backend, Controller
from state import State
from tools.affine_slot_prior import grid, render_regions


def synthetic():
    parameters = [.24, 310, 175, 39, 32, -8, .33]
    top, material, _, _ = render_regions(grid((300, 400)), parameters, 220, [0, 5])
    image = np.full((300, 400, 3), 255, dtype=np.uint8)
    image[material] = [30, 60, 85]
    image[top] = [80, 140, 200]
    mask = np.zeros((300, 400), dtype=bool)
    mask[30:270, 20:175] = True
    observed = image.copy()
    observed[mask] = 160
    baseline = image.copy()
    baseline[mask & (np.indices(mask.shape)[1] > 90) & (image.min(2) > 240)
        & (np.abs(grid(mask.shape)[..., 1] - 125) < 10)] = [80, 140, 200]
    return observed, mask, material & ~mask, baseline


class GeometryPriorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, enabled=True, insufficient=False):
        observed, mask, visible, baseline = synthetic()
        directory = self.root / 'run'
        inputs = directory / 'input_A'
        inputs.mkdir(parents=True)
        (directory / 'input_B').mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.fromarray(observed).save(inputs / name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(inputs / 'occluder_mask.png')
        Image.fromarray((visible & (not insufficient)).astype(np.uint8) * 255).save(inputs / 'A_visible_mask.png')
        save(inputs / 'camera.json', dict(projection='orthographic'))
        save(inputs / 'observation.json', dict(crop_xyxy=[0, 0, 400, 300]))
        (inputs / 'prompt.txt').write_text('Complete the slotted strip.')
        state = State.create(directory, dict(case_id='synthetic_slot', attachment_type='pin_in_slot',
            intent='Complete A', imports={}, generation_authorized=False, mm_geometry_prior_v1=enabled))
        save(directory / 'inputs.json', dict(A=manifest(inputs), B={}))
        for role in ROLES:
            save(directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(directory / 'memory/global/cross_role_index.json', [])
        backend = Backend(state)
        source = state.begin('mm', 'mm', 'default')
        root = backend.prepare(source)
        output = root / 'outputs/mm'
        output.mkdir()
        Image.fromarray(baseline).save(output / 'A_completed.png')
        Image.fromarray(np.dstack([baseline, (baseline.min(2) < 245).astype(np.uint8) * 255])).save(output / 'A_completed_rgba.png')
        Image.fromarray(baseline).resize((1024, 1024)).save(output / 'output_native.png')
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / 'edit_mask.png')
        (output / 'prompt.txt').write_text('Historical synthetic prompt')
        save(root / 'outputs/roi_tracking_v1/manifest.json', dict(sources={'outputs/mm/A_completed.png': digest(output / 'A_completed.png')}))
        state.produced(source, dict(hard_pass=True, media=[]), manifest(root))
        state.review('mm', 'mm', source['artifact_hash'], dict(body_consistency=False, target_intent=False), 'Visible parallel edges support testing a slot prior', ['shortened_slot'])
        return state, backend, source

    def correct(self, backend, source):
        return backend.execute('mm', 'mm', operation='geometry_prior', parameters=dict(prior=PRIOR),
            plan=dict(cause='Visible parallel sides and rounded right end support a constant-width slotted strip hypothesis',
                change='Test registered affine capsule prior, preserving original and length alternatives',
                expected_check='Visible fit, exact observed pixels, independent recomputation and visual review', evidence_ids=[source['id']]))

    def test_real_cpu_worker_review_handoff_and_downstream_binding(self):
        state, backend, source = self.fixture()
        source_files = dict(source['files'])
        result = self.correct(backend, source)
        self.assertTrue(result['hard_pass'], state.latest('mm')['receipt'])
        attempt = state.latest('mm')
        self.assertEqual(attempt['status'], 'awaiting_review')
        self.assertFalse(state.data['handoffs'])
        root = backend.root(attempt)
        self.assertFalse((root / 'inputs/B_full.ply').exists())
        self.assertFalse((root / 'outputs/roi_tracking_v1').exists())
        self.assertTrue((root / 'outputs/mm/geometry_prior/source.png').is_file())
        self.assertEqual(read(root / 'outputs/mm/geometry_prior/result.json')['selected'], 'nominal')
        verify(backend.root(source), source_files)
        self.assertEqual(source['status'], 'rejected')
        with self.assertRaises(PermissionError):
            state.begin('trellis', 'trellis', 'default')
        state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Synthetic candidate visually reviewed', [])
        with self.assertRaises(ValueError):
            state.begin('trellis', 'trellis', 'default')
        self.assertEqual(state.role(), 'global')
        global_body = json.loads(Controller(state.directory).snapshot('global')[1]['content'][0]['text'])
        self.assertIn('mm_geometry_prior_contract', global_body)
        state.approve_handoff('global', True, 'Accept synthetic candidate; hidden length remains uncertain')
        downstream = backend.prepare(state.begin('trellis', 'trellis', 'default'))
        prepare_tracking(downstream, 'trellis', root)
        tracking = read(downstream / 'generation_tracking_preparation.json')
        self.assertEqual(tracking['upstream_image_processing']['prior'], PRIOR)
        scripts = PROJECT / 'experiments/interface_batch_v2/scripts'
        command = 'import sys; sys.path.insert(0, ' + repr(str(scripts)) + '); from roi_tracking import record_mm_outputs; record_mm_outputs()'
        environment = dict(os.environ, INTERFACE_CASE_ROOT=str(downstream), PYTHONDONTWRITEBYTECODE='1')
        tracked = subprocess.run([CPU, '-c', command], env=environment, capture_output=True, text=True)
        self.assertEqual(tracked.returncode, 0, tracked.stderr)
        document = read(downstream / 'outputs/roi_tracking_v1/manifest.json')
        self.assertEqual(document['sources']['outputs/mm/A_completed.png'], digest(root / 'outputs/mm/A_completed.png'))
        self.assertNotEqual(document['sources']['outputs/mm/A_completed.png'], digest(backend.root(source) / 'outputs/mm/A_completed.png'))
        self.assertFalse((downstream / 'outputs/G4').exists())

    def test_inapplicable_prior_preserves_source_but_cannot_pass(self):
        state, backend, source = self.fixture(insufficient=True)
        result = self.correct(backend, source)
        self.assertFalse(result['hard_pass'])
        attempt = state.latest('mm')
        self.assertFalse(attempt['receipt']['checks']['geometric_prior_applicable'])
        root = backend.root(attempt)
        self.assertEqual(digest(root / 'outputs/mm/A_completed.png'), digest(backend.root(source) / 'outputs/mm/A_completed.png'))
        reviewed = state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Cannot override numeric prior failure', [])
        self.assertEqual(reviewed['status'], 'rejected')
        with self.assertRaisesRegex(ValueError, 'recursively'):
            self.correct(backend, attempt)

    def test_independent_inspection_rejects_hidden_pixel_tampering(self):
        state, backend, source = self.fixture()
        self.correct(backend, source)
        root = backend.root(state.latest('mm'))
        path = root / 'outputs/mm/A_completed.png'
        image = np.array(Image.open(path))
        image[100, 100] = [0, 0, 0]
        Image.fromarray(image).save(path)
        receipt = inspect(root)
        self.assertFalse(receipt['hard_pass'])
        self.assertFalse(receipt['checks']['independent_candidate_matches'])

    def test_frozen_corrected_import_is_self_contained_and_reinspected(self):
        state, backend, source = self.fixture()
        self.assertTrue(self.correct(backend, source)['hard_pass'])
        corrected = backend.root(state.latest('mm'))
        from common import copy_tree
        directory = self.root / 'import_run'
        copy_tree(state.directory / 'input_A', directory / 'input_A')
        (directory / 'input_B').mkdir()
        files = {name: checksum for name, checksum in manifest(corrected).items() if name.startswith('outputs/mm/')}
        imported = State.create(directory, dict(state.spec, imports=dict(mm=dict(root=str(corrected), files=files))))
        imported_backend = Backend(imported)
        result = imported_backend.execute('mm', 'mm')
        self.assertTrue(result['hard_pass'], imported.latest('mm')['receipt'])
        self.assertEqual(imported.latest('mm')['operation'], 'import')
        self.assertTrue(imported.latest('mm')['receipt']['checks']['source_and_inputs_verified'])
        self.assertFalse((imported_backend.root(imported.latest('mm')) / 'inputs/mm_geometry_source.png').exists())

    def test_disabled_old_run_does_not_silently_upgrade(self):
        state, backend, source = self.fixture(enabled=False)
        with patch.object(backend, 'run_worker') as worker:
            with self.assertRaises(PermissionError):
                self.correct(backend, source)
            worker.assert_not_called()
        self.assertEqual(len(state.data['attempts']), 1)
        body = json.loads(Controller(state.directory).snapshot('mm')[1]['content'][0]['text'])
        self.assertNotIn('mm_geometry_prior_contract', body)

    def test_invalid_parameters_never_create_attempt(self):
        state, backend, source = self.fixture()
        for parameters in ({}, dict(prior='cuboid'), dict(prior=PRIOR, hidden_length=300), dict(prior=PRIOR, selected='longer')):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                backend.execute('mm', 'mm', operation='geometry_prior', parameters=parameters)
        with self.assertRaises(ValueError):
            validate_parameters('repair', 'geometry_prior', dict(prior=PRIOR))
        self.assertEqual(len(state.data['attempts']), 1)

    def test_requires_review_and_source_evidence(self):
        state, backend, source = self.fixture()
        source['status'] = 'awaiting_review'
        with self.assertRaisesRegex(ValueError, 'Review the current MM'):
            self.correct(backend, source)
        source['status'] = 'rejected'
        with self.assertRaisesRegex(ValueError, 'cite the reviewed source'):
            backend.execute('mm', 'mm', operation='geometry_prior', parameters=dict(prior=PRIOR))

    def test_gt_b_and_outside_writes_are_blocked(self):
        for target, mode in [(str(PROJECT / 'selection/scoring_only/A_complete.png'), 'rb'),
                (str(self.root / 'inputs/B_full.ply'), 'rb'), (str(HERE / 'memory/forbidden.json'), 'w'),
                (str(self.root / 'inputs/A_occluded.png'), 'w')]:
            script = f'from mm_geometry_prior import isolate; isolate({str(self.root)!r}); open({target!r}, {mode!r})'
            result = subprocess.run([CPU, '-B', '-c', script], cwd=HERE, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Geometry-prior file access denied', result.stderr)

    def test_original_case_reproduces_frozen_nominal_without_gt(self):
        experiment = HERE / 'experiments/pin_slot_17452_geometry_prior_v1'
        observed = np.array(Image.open(experiment / 'inputs/observed.png').convert('RGB'))
        mask = np.array(Image.open(experiment / 'inputs/mask.png').convert('L')) > 127
        visible = np.array(Image.open(experiment / 'inputs/visible_material.png').convert('L')) > 127
        baseline = np.array(Image.open(experiment / 'inputs/mm_baseline.png').convert('RGB'))
        prediction, images, passed = infer((observed, mask, visible, baseline))
        self.assertTrue(passed, prediction)
        np.testing.assert_array_equal(images['nominal'], np.array(Image.open(experiment / 'outputs/nominal.png').convert('RGB')))
        self.assertEqual(prediction['candidates']['nominal']['slot_components'], 1)

    def test_visible_nonregular_gap_is_not_forced_into_prior(self):
        observed, mask, visible, baseline = synthetic()
        baseline[110:200, 230:255] = 255
        observed[~mask] = baseline[~mask]
        visible &= observed.min(2) < 240
        prediction, _, passed = infer((observed, mask, visible, baseline))
        self.assertFalse(passed)
        self.assertEqual(prediction['status'], 'prior_rejected')

    def test_source_mm_visible_changes_rejected(self):
        observed, mask, visible, baseline = synthetic()
        baseline[0, 0] = 0
        prediction, _, passed = infer((observed, mask, visible, baseline))
        self.assertFalse(passed)
        self.assertIn('protected pixels', prediction['reason'])

    def test_input_symlink_cannot_expand_read_permissions(self):
        (self.root / 'inputs').mkdir()
        target = self.root / 'outside_secret.png'
        target.write_bytes(b'not an allowed input')
        alias = self.root / 'inputs/A_occluded.png'
        alias.symlink_to(target)
        script = f'from mm_geometry_prior import isolate; isolate({str(self.root)!r}); open({str(alias)!r}, "rb")'
        result = subprocess.run([CPU, '-B', '-c', script], cwd=HERE, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Geometry-prior file access denied', result.stderr)


if __name__ == '__main__':
    unittest.main()
