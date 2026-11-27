import unittest

import numpy as np
import trimesh

from channel_geometry import Evaluator, engagement, mesh_from, propose, slab_bounds, solid


class ChannelTests(unittest.TestCase):
    def test_entrypoint_imports_local_paths(self):
        import run_search
        import render_results
        self.assertEqual(run_search.HERE.name, 'channel_assembly_v1')
        self.assertEqual(render_results.HERE, run_search.HERE)

    def setUp(self):
        self.candidate = dict(bounds_mm=[[-10., -15., -4.], [10., 15., 4.]],
            opening_axis=1, supported_wall_directions=4, minimum_engagement_fraction=.5)
        outer = solid(trimesh.creation.box(extents=[24., 30., 12.]))
        inner = solid(trimesh.creation.box(extents=[20., 34., 8.]))
        self.housing = mesh_from(outer - inner)
        self.mating = trimesh.creation.box(extents=[18., 25., 6.])

    def test_clear_contained_body(self):
        report = Evaluator(self.housing, self.mating, self.candidate).evaluate(np.eye(3), np.zeros(3))
        self.assertTrue(report['static_pass'])
        self.assertEqual(report['full_B_overlap_mm3'], 0)

    def test_disjoint_parts_rejected(self):
        report = Evaluator(self.housing, self.mating, self.candidate).evaluate(np.eye(3), np.array([0., 100., 0.]))
        self.assertFalse(report['static_pass'])
        self.assertEqual(report['full_B_overlap_mm3'], 0)

    def test_too_shallow_rejected(self):
        report = Evaluator(self.housing, self.mating, self.candidate).evaluate(np.eye(3), np.array([0., 25., 0.]))
        self.assertFalse(report['engagement_pass'])

    def test_full_B_head_collision(self):
        head = trimesh.creation.box(extents=[26., 4., 10.])
        head.apply_translation([0., 11., 0.])
        headed = mesh_from(solid(self.mating) + solid(head))
        report = Evaluator(self.housing, headed, self.candidate).evaluate(np.eye(3), np.zeros(3))
        self.assertFalse(report['static_pass'])
        self.assertGreater(report['full_B_overlap_mm3'], 0)

    def test_head_allowed_outside_channel(self):
        body = self.mating.copy()
        body.apply_translation([0., 5., 0.])
        head = trimesh.creation.box(extents=[26., 4., 10.])
        head.apply_translation([0., 17.5, 0.])
        headed = mesh_from(solid(body) + solid(head))
        report = Evaluator(self.housing, headed, self.candidate).evaluate(np.eye(3), np.zeros(3))
        self.assertTrue(report['static_pass'])

    def test_slice_catches_edges_without_inside_vertices(self):
        body = trimesh.creation.box(extents=[18., 100., 6.])
        bounds = slab_bounds(body.vertices, body.edges_unique, 1, -15., 15.)
        self.assertTrue(np.allclose(bounds, [[-9., -15., -3.], [9., 15., 3.]]))

    def test_rotation_is_rigid_and_B_fixed(self):
        vertices = self.mating.vertices.copy()
        records = propose(self.mating, self.candidate)
        self.assertLessEqual(len(records), 1080)
        self.assertTrue(np.array_equal(vertices, self.mating.vertices))
        for record in records:
            rotation = np.asarray(record['A_to_B_R'])
            self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3)))
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)

    def test_support_and_material_required(self):
        self.candidate['supported_wall_directions'] = 3
        report = Evaluator(self.housing, self.mating, self.candidate).evaluate(np.eye(3), np.zeros(3))
        self.assertFalse(report['static_pass'])


if __name__ == '__main__':
    unittest.main()
