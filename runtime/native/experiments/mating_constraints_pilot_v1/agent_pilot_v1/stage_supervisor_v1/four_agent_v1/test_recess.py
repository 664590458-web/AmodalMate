from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from common import HERE, digest, read, save
from adapters import candidates, inspect_b, repair, assemble, model_hash
from exploration import profile
from regions import mesh_from, solid, validate_proposal
from tools.rectangular_recess import block_candidates, locate_recesses, Evaluator


def fixed_fixture():
    outside = trimesh.creation.box(extents=[30, 20, 20])
    cavity = trimesh.creation.box(bounds=[[-16, -6, -5], [5, 6, 5]])
    return mesh_from(solid(outside) - solid(cavity))


class RecessTests(unittest.TestCase):
    def setUp(self):
        self.fixed = fixed_fixture()
        self.recesses = locate_recesses(self.fixed)
        self.assertEqual(len(self.recesses), 1)
        self.block = trimesh.creation.box(extents=[24, 12, 10])

    def evaluate(self, block=None, translation=None, rotation=None, acceptance_profile=None):
        block = self.block if block is None else block
        return Evaluator(block, self.fixed, block_candidates(block)[0], self.recesses[0],
            profile() if acceptance_profile is None else acceptance_profile).evaluate(
                np.eye(3) if rotation is None else rotation, [-10, 0, 0] if translation is None else translation)

    def test_exact_fit_and_source_free_detection(self):
        result = self.evaluate()
        self.assertTrue(result['strict_pass'])
        self.assertTrue(result['static_pass'])
        self.assertEqual(result['full_B_overlap_mm3'], 0)
        self.assertFalse(self.recesses[0]['GT_used'])

    def test_small_overlap_is_approximate_not_strict(self):
        result = self.evaluate(trimesh.creation.box(extents=[24, 12.02, 10]))
        self.assertTrue(result['approximate_pass'])
        self.assertFalse(result['strict_pass'])
        self.assertGreater(result['full_B_overlap_mm3'], 1e-6)

    def test_small_gap_is_approximate_not_strict(self):
        result = self.evaluate(trimesh.creation.box(extents=[24, 10, 10]))
        self.assertTrue(result['approximate_pass'])
        self.assertFalse(result['strict_pass'])

    def test_protruding_head_does_not_require_recess_width(self):
        head = trimesh.creation.box(bounds=[[-18, -9, -8], [-10, 9, 8]])
        block = mesh_from(solid(self.block) + solid(head))
        candidate = dict(frame=np.eye(3).tolist())
        result = Evaluator(block, self.fixed, candidate, self.recesses[0], profile()).evaluate(np.eye(3), [-10, 0, 0])
        self.assertTrue(result['strict_pass'])
        self.assertEqual(result['full_B_overlap_mm3'], 0)
        collision = Evaluator(block, self.fixed, candidate, self.recesses[0], profile()).evaluate(np.eye(3), [-4, 0, 0])
        self.assertFalse(collision['static_pass'])
        self.assertGreater(collision['full_B_overlap_mm3'], 0)

    def test_deep_overlap_and_wrong_scale_are_rejected(self):
        self.assertFalse(self.evaluate(trimesh.creation.box(extents=[24, 13, 10]))['static_pass'])
        self.assertFalse(self.evaluate(trimesh.creation.box(extents=[.024, .012, .010]))['static_pass'])

    def test_separation_and_insufficient_insertion_are_rejected(self):
        for translation in ([-60, 0, 0], [-25, 0, 0]):
            result = self.evaluate(translation=translation)
            self.assertEqual(result['full_B_overlap_mm3'], 0)
            self.assertFalse(result['static_pass'])

    def test_obstructed_volume_is_not_certified_as_empty_recess(self):
        obstruction = trimesh.creation.box(bounds=[[-9, -6, -5], [-6, 6, 5]])
        fixed = mesh_from(solid(self.fixed) + solid(obstruction))
        evaluator = Evaluator(self.block, fixed, block_candidates(self.block)[0], self.recesses[0], profile())
        result = evaluator.evaluate(np.eye(3), [-10, 0, 0])
        self.assertGreater(result['overlap_fraction_smaller_part'], .005)
        self.assertFalse(result['static_pass'])

    def test_cannot_weaken_profile_or_use_nonrigid_pose(self):
        changed = profile()
        changed['maximum_overlap_fraction_smaller_part'] = 1.
        with self.assertRaises(ValueError):
            self.evaluate(acceptance_profile=changed)
        with self.assertRaises(ValueError):
            self.evaluate(rotation=np.eye(3) * .9)

    def test_open_mesh_and_unrelated_round_body_rejected(self):
        mesh = self.block.copy()
        mesh.update_faces(np.arange(len(mesh.faces) - 1))
        with self.assertRaises(ValueError):
            block_candidates(mesh)
        self.assertEqual(block_candidates(trimesh.creation.icosphere(subdivisions=2)), [])

    def test_pipeline_export_reloads_and_preserves_B(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'cache') as directory:
            root = Path(directory)
            (root / 'outputs/solid_repair_final').mkdir(parents=True)
            (root / 'inputs').mkdir()
            np.savez_compressed(root / 'outputs/solid_repair_final/raw.npz', vertices=self.block.vertices, faces=self.block.faces)
            save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
            self.fixed.export(root / 'inputs/B_full.ply')
            initial_b = digest(root / 'inputs/B_full.ply')
            kind = 'rectangular_block_in_fixed_recess'
            self.assertTrue(candidates(root, kind)['candidates'])
            self.assertTrue(inspect_b(root, kind)['recesses'])
            region = validate_proposal(dict(coordinate_frame='A_native_mm', model_hash=model_hash(root),
                volumes=[dict(type='box', bounds_mm=[[-20, -10, -10], [20, 10, 10]])],
                reason='Synthetic fixture region for identity edit and immutable B check', evidence_ids=['candidate']), model_hash(root), {'candidate'})
            region['status'] = 'approved'
            self.assertTrue(repair(root, kind, region)['passed'])
            result = assemble(root, kind, acceptance_profile=profile())
            self.assertTrue(result['passed'])
            self.assertTrue(result['strict_passed'])
            self.assertTrue(result['export_validation']['B_faces_unchanged'])
            self.assertEqual(initial_b, digest(root / 'inputs/B_full.ply'))
            self.assertTrue((root / 'outputs/stage_assembly/assembly.glb').exists())


if __name__ == '__main__':
    unittest.main()
