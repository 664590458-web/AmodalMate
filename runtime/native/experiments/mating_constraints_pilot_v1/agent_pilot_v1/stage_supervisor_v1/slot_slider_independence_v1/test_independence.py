import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from config import HERE, read, save
from mating import assemble, candidates, certify, evaluate, fit_rank, repair_check, solid


def mesh_from(value):
    arrays = value.to_mesh64()
    return trimesh.Trimesh(arrays.vert_properties[:, :3], arrays.tri_verts, process=False)


class IndependenceTests(unittest.TestCase):
    def setUp(self):
        outer = solid(trimesh.creation.box(extents=[24., 30., 12.]))
        cavity = trimesh.creation.box(extents=[20., 28., 8.])
        cavity.apply_translation([0., -3., 0.])
        self.housing = mesh_from(outer - solid(cavity))
        self.candidate = certify(self.housing, np.eye(3), np.zeros(3), 'cavity_00')
        self.mating = trimesh.creation.box(extents=[18., 40., 6.])

    def test_blind_recess_five_walls(self):
        self.assertEqual(self.candidate['supported_wall_directions'], 5)
        self.assertEqual(self.candidate['opening_axis'], 1)
        self.assertFalse(self.candidate['B_used_for_location'])

    def test_solid_block_is_not_a_recess(self):
        block = trimesh.creation.box(extents=[24., 30., 12.])
        self.assertIsNone(certify(block, np.eye(3), np.zeros(3), 'bad'))

    def test_scale_or_improper_candidate_frame_rejected(self):
        with self.assertRaises(ValueError):
            certify(self.housing, np.eye(3) * 2, np.zeros(3), 'bad')

    def test_protruding_B_can_engage_open_side(self):
        result = evaluate(solid(self.housing), self.mating, self.candidate, np.eye(3), np.array([0., 10., 0.]))
        self.assertTrue(result['static_pass'])
        self.assertEqual(result['full_B_overlap_mm3'], 0)

    def test_closed_side_collision_rejected(self):
        result = evaluate(solid(self.housing), self.mating, self.candidate, np.eye(3), np.zeros(3))
        self.assertFalse(result['static_pass'])
        self.assertGreater(result['full_B_overlap_mm3'], 0)

    def test_disjoint_not_assembled(self):
        result = evaluate(solid(self.housing), self.mating, self.candidate, np.eye(3), np.array([0., 100., 0.]))
        self.assertFalse(result['static_pass'])
        self.assertEqual(result['full_B_overlap_mm3'], 0)

    def test_tiny_overlap_rejected(self):
        result = evaluate(solid(self.housing), self.mating, self.candidate, np.eye(3), np.array([0., 34., 0.]))
        self.assertFalse(result['engagement_pass'])

    def test_fit_rank_does_not_prefer_loose_extra_depth(self):
        close = dict(transverse_clearances_mm=[[1., 1.], [1., 1.]], engagement_mm=25.)
        loose = dict(transverse_clearances_mm=[[5., 1.], [5., 1.]], engagement_mm=26.)
        self.assertLess(fit_rank(close, self.candidate), fit_rank(loose, self.candidate))

    def create_root(self, directory):
        root = Path(directory)
        for name in ('inputs', 'outputs/solid_repair_final', 'outputs/scale_then_axis_v1/observation', 'outputs/stage_repair'):
            (root / name).mkdir(parents=True, exist_ok=True)
        for folder in ('solid_repair_final', 'stage_repair'):
            np.savez_compressed(root / 'outputs' / folder / ('repaired.npz' if folder == 'stage_repair' else 'raw.npz'),
                vertices=self.housing.vertices, faces=self.housing.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
        self.mating.export(root / 'inputs/B_full.ply')
        return root

    def test_default_candidate_identity_repair_and_export(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = self.create_root(directory)
            frozen = candidates(root)
            self.assertTrue(frozen['candidates'])
            self.assertTrue(repair_check(root)['passed'])
            outcome = assemble(root)
            self.assertTrue(outcome['passed'])
            self.assertTrue(outcome['export_validation']['static_pass'])
            self.assertLessEqual(outcome['export_validation']['B_vertex_quantization_error_mm'], 1e-12)

    def test_global_edit_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = self.create_root(directory)
            candidates(root)
            shifted = self.housing.copy()
            shifted.apply_translation([100., 0., 0.])
            np.savez_compressed(root / 'outputs/stage_repair/repaired.npz', vertices=shifted.vertices, faces=shifted.faces)
            self.assertFalse(repair_check(root)['passed'])

    def test_controller_and_tools_import(self):
        from independent_runtime import IndependentBackend, IndependentController, register_tools
        register_tools()
        import controller
        names = {row['name'] for row in controller.TOOLS}
        self.assertIn('explore_new_method', names)
        self.assertIn('reassess_existing', names)
        self.assertIn('authorize_cleanup_trial', names)


if __name__ == '__main__':
    unittest.main()
