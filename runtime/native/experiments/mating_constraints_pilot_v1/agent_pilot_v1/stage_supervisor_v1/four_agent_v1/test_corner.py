from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from common import HERE, digest, save
from adapters import assemble, candidates, model_hash, repair
from containment_geometry import mesh_from, solid
from exploration import corner_profile
from regions import validate_proposal
from tools.corner_frame import Evaluator, detect_corners


def fixture():
    first = trimesh.creation.box(bounds=[[-1, -1, -.5], [9, 0, .5]])
    second = trimesh.creation.box(bounds=[[-1, 0, -.5], [0, 9, .5]])
    frame = mesh_from(solid(first) + solid(second))
    plate = trimesh.creation.box(bounds=[[0, 0, -.5], [9, 9, .5]])
    return frame, plate


class CornerTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.plate = fixture()
        self.candidates = detect_corners(self.frame)
        self.assertTrue(self.candidates)
        self.evaluator = Evaluator(self.frame, self.plate, self.candidates[0], corner_profile())

    def evaluate(self, translation):
        return self.evaluator.evaluate(np.eye(3), translation)

    def test_exact_two_wall_fit(self):
        result = self.evaluate([0, 0, 0])
        self.assertTrue(result['static_pass'])
        self.assertTrue(result['strict_pass'])
        self.assertEqual(result['full_B_overlap_mm3'], 0.)
        self.assertEqual(len(result['surfaces']), 2)

    def test_small_clearance_is_approximate_only(self):
        result = self.evaluate([-.05, -.05, 0])
        self.assertTrue(result['approximate_pass'])
        self.assertFalse(result['strict_pass'])

    def test_disjoint_and_only_one_wall_rejected(self):
        for translation in ([-1, -1, 0], [0, -1, 0], [0, 0, 2], [20, 20, 20]):
            result = self.evaluate(translation)
            self.assertEqual(result['full_B_overlap_mm3'], 0.)
            self.assertFalse(result['static_pass'])

    def test_deep_collision_rejected(self):
        result = self.evaluate([.5, .5, 0])
        self.assertGreater(result['full_B_overlap_mm3'], 0.)
        self.assertFalse(result['static_pass'])

    def test_rigid_and_profile_protection(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(np.eye(3) * 2, [0, 0, 0])
        policy = corner_profile()
        policy['maximum_overlap_fraction_smaller_part'] = 1.
        with self.assertRaises(ValueError):
            Evaluator(self.frame, self.plate, self.candidates[0], policy)

    def test_solid_box_is_not_a_corner(self):
        self.assertEqual(detect_corners(trimesh.creation.box(extents=[10, 10, 1])), [])

    def test_orientation_invariant_detection_and_search(self):
        transformed = self.frame.copy()
        rotation = Rotation.from_euler('xyz', [17, 42, 23], degrees=True).as_matrix()
        transformed.vertices = transformed.vertices @ rotation.T + [2, -3, 1]
        detected = detect_corners(transformed)
        self.assertTrue(detected)
        evaluator = Evaluator(transformed, self.plate, detected[0], corner_profile())
        self.assertTrue(any(evaluator.evaluate(pose['A_to_B_R'], pose['A_to_B_t_mm'])['strict_pass'] for pose in evaluator.poses()))

    def test_short_contact_rejected(self):
        result = self.evaluate([7.5, 0, 0])
        self.assertFalse(result['static_pass'])

    def test_export_and_complete_B_immutability(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'cache') as directory:
            root = Path(directory)
            (root / 'outputs/solid_repair_final').mkdir(parents=True)
            (root / 'inputs').mkdir()
            np.savez_compressed(root / 'outputs/solid_repair_final/raw.npz', vertices=self.frame.vertices, faces=self.frame.faces)
            save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
            self.plate.export(root / 'inputs/B_full.ply')
            before = digest(root / 'inputs/B_full.ply')
            kind = 'orthogonal_corner_frame_plate'
            self.assertTrue(candidates(root, kind)['candidates'])
            region = validate_proposal(dict(coordinate_frame='A_native_mm', model_hash=model_hash(root),
                volumes=[dict(type='box', bounds_mm=[[-2, -2, -2], [10, 10, 2]])],
                reason='Synthetic current A region for export validation, not a source example', evidence_ids=['candidate']),
                model_hash(root), {'candidate'})
            region['status'] = 'approved'
            self.assertTrue(repair(root, kind, region)['passed'])
            result = assemble(root, kind, acceptance_profile=corner_profile())
            self.assertTrue(result['passed'])
            self.assertTrue(result['strict_passed'])
            self.assertEqual(digest(root / 'inputs/B_full.ply'), before)
            self.assertTrue(result['export_validation']['B_faces_unchanged'])
            self.assertLessEqual(len(result['all_records']), 1248)


if __name__ == '__main__':
    unittest.main()
