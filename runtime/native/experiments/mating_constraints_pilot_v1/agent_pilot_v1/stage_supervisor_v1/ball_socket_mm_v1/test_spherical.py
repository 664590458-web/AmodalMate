import json
import tempfile
import unittest
from pathlib import Path

from config import HERE, read, save
import numpy as np
import trimesh
from mating import assemble, candidates, default_repair, evaluate, fit_spheres, frame, load_A, load_B, mesh_from, repair_check, solid, spherical_cutter, support, validate_pose


class SphericalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.radius = 3.7
        outer = trimesh.creation.cylinder(radius=5., height=4.8, sections=96)
        outer.apply_translation([0., 0., -1.9])
        cls.housing = mesh_from(solid(outer) - spherical_cutter(cls.radius, [0., 0., 0.]))
        ball = trimesh.creation.icosphere(subdivisions=3, radius=cls.radius)
        rod = trimesh.creation.cylinder(radius=1.2, height=9., sections=48)
        rod.apply_translation([0., 0., 5.])
        cls.mating = mesh_from(solid(ball) + solid(rod))
        cls.feature = dict(center_mm=[0., 0., 0.], radius_mm=cls.radius, opening_axis=[0., 0., 1.])
        cls.candidate = dict(id='sphere_00', center_mm=[0., 0., 0.], radius_mm=cls.radius,
            opening_axis=[0., 0., 1.], edit_radius_mm=1.25 * cls.radius,
            edit_axial_range_mm=[-1.2 * cls.radius, .2 * cls.radius])

    def test_supported_socket_and_full_B(self):
        self.assertTrue(support(self.housing, [0., 0., 0.], self.radius, [0., 0., 1.])['passed'])
        self.assertTrue(evaluate(self.housing, self.mating, self.candidate, self.feature, np.eye(3), np.zeros(3))['static_pass'])

    def test_separation_is_not_fit(self):
        result = evaluate(self.housing, self.mating, self.candidate, self.feature, np.eye(3), [15., 0., 0.])
        self.assertTrue(result['full_B_collision_pass'])
        self.assertFalse(result['static_pass'])

    def test_full_B_head_collision(self):
        obstruction = trimesh.creation.box(extents=[4., 4., 2.])
        obstruction.apply_translation([4., 0., -2.])
        headed = mesh_from(solid(self.mating) + solid(obstruction))
        result = evaluate(self.housing, headed, self.candidate, self.feature, np.eye(3), np.zeros(3))
        self.assertFalse(result['full_B_collision_pass'])
        self.assertFalse(result['static_pass'])

    def test_empty_space_and_blocked_cavity_rejected(self):
        box = trimesh.creation.box(extents=[10., 10., 10.])
        self.assertFalse(support(box, [0., 0., 0.], self.radius, [0., 0., 1.])['passed'])
        self.assertFalse(support(self.housing, [20., 0., 0.], self.radius, [0., 0., 1.])['passed'])

    def test_wrong_radius_rejected(self):
        feature = dict(self.feature, radius_mm=self.radius * .9)
        self.assertFalse(evaluate(self.housing, self.mating, self.candidate, feature, np.eye(3), np.zeros(3))['static_pass'])

    def test_pose_no_scaling(self):
        with self.assertRaises(ValueError):
            validate_pose(np.eye(3) * 1.1, np.zeros(3))

    def test_sphere_fits_not_GT(self):
        convex = fit_spheres(self.mating, concave=False)
        concave = fit_spheres(self.housing, concave=True)
        self.assertTrue(convex)
        self.assertTrue(concave)
        self.assertAlmostEqual(convex[0]['radius_mm'], self.radius, places=3)

    def test_repair_pipeline_is_bounded(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix='synthetic_') as temporary:
            root = Path(temporary)
            (root / 'outputs/solid_repair_final').mkdir(parents=True)
            (root / 'inputs').mkdir()
            np.savez_compressed(root / 'outputs/solid_repair_final/raw.npz', vertices=self.housing.vertices, faces=self.housing.faces)
            save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
            self.mating.export(root / 'inputs/B_full.ply', encoding='binary_little_endian')
            result = candidates(root, [self.candidate])
            self.assertEqual(len(result['candidates']), 1)
            default_repair(root)
            checked = repair_check(root)
            self.assertIs(type(checked['passed']), bool)
            self.assertTrue(checked['passed'])
            save(root / 'outputs/stage_repair/results.json', checked)
            self.assertEqual(read(root / 'outputs/stage_repair/results.json'), checked)
            modified, scale = load_A(root, repaired=True)
            mating, feature = load_B(root)
            self.assertTrue(evaluate(modified, mating, result['candidates'][0], feature, np.eye(3), np.zeros(3))['static_pass'])
            exported = assemble(root, [dict(candidate_id='sphere_00', A_to_B_R=np.eye(3).tolist(), A_to_B_t_mm=[0., 0., 0.])])
            self.assertTrue(exported['passed'])
            self.assertTrue(exported['export_validation']['B_faces_unchanged'])
            self.assertLessEqual(exported['export_validation']['B_vertex_error_mm'], .001)


if __name__ == '__main__':
    unittest.main()
