import unittest

import numpy as np
import trimesh

from select_shell import direct_crossings, surface_distances, select


class ShellSelectionTests(unittest.TestCase):
    def setUp(self):
        self.outer = trimesh.creation.annulus(r_min=1., r_max=2., height=1., sections=128)
        self.inner = trimesh.creation.annulus(r_min=1.08, r_max=1.92, height=.8, sections=128)
        self.reference = {'axis': [0., 0., 1.], 'origin_mm': [0., 0., 0.], 'radius_mm': 1.}

    def test_two_closed_outward_shells_selected_by_containment_not_face_count(self):
        model = trimesh.util.concatenate([self.inner, self.outer])
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 24)
        self.assertEqual(result['outer_component'], 1)
        self.assertIsNotNone(candidate)
        self.assertEqual(result['target_checks']['single_wall_support_after'], 384)
        self.assertEqual(result['target_checks']['aperture_clear_after'], 97)

    def test_open_duplicate_inner_shell_allowed(self):
        side_faces = np.flatnonzero((abs(self.inner.face_normals[:, 2]) < 1e-8) & (np.linalg.norm(self.inner.triangles_center[:, :2], axis=1) > 1.8))
        self.inner.update_faces(np.arange(len(self.inner.faces)) != side_faces[0])
        model = trimesh.util.concatenate([self.outer, self.inner])
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 24)
        self.assertIsNotNone(candidate)
        self.assertTrue(result['is_volume'])

    def test_legitimate_inward_cavity_not_deleted(self):
        self.inner.invert()
        model = trimesh.util.concatenate([self.outer, self.inner])
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 16)
        self.assertIsNone(candidate)
        self.assertIn('legitimate cavity', result['reason'])

    def test_single_connected_mesh_abstains(self):
        result, candidate = select(self.outer.vertices, self.outer.faces, 1., self.reference, 16)
        self.assertIsNone(candidate)
        self.assertEqual(result['component_count'], 1)

    def test_exterior_fragment_not_deleted(self):
        self.inner.apply_translation([5., 0., 0.])
        model = trimesh.util.concatenate([self.outer, self.inner])
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 16)
        self.assertIsNone(candidate)

    def test_hole_mismatch_rejected(self):
        model = trimesh.util.concatenate([self.outer, self.inner])
        self.reference['radius_mm'] = 3.
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 16)
        self.assertIsNone(candidate)
        self.assertFalse(result['target_checks']['passed'])

    def test_triangle_coordinates_exactly_preserved(self):
        model = trimesh.util.concatenate([self.outer, self.inner])
        before = model.vertices.copy()
        result, candidate = select(model.vertices, model.faces, 1., self.reference, 16)
        np.testing.assert_array_equal(before, model.vertices)
        np.testing.assert_array_equal(candidate['vertices'][candidate['faces']], model.vertices[model.faces[candidate['source_face_ids']]])

    def test_direct_crossings_of_nested_boxes(self):
        model = trimesh.util.concatenate([trimesh.creation.box(extents=[4., 4., 4.]), trimesh.creation.box(extents=[2., 2., 2.])])
        values = direct_crossings(model, np.array([.12, .21, -10.]), np.array([0., 0., 1.]))
        np.testing.assert_allclose(values, [8., 9., 11., 12.])

    def test_distance_query_matches_exhaustive(self):
        points = np.array([[2., .2, .1], [.1, .2, .1], [.9, .3, .2]])
        expected = trimesh.proximity.closest_point_naive(self.outer, points)[1]
        np.testing.assert_allclose(surface_distances(self.outer, points), expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
