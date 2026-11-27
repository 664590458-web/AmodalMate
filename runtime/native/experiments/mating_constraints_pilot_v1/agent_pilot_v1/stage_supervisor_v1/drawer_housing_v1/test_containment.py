import unittest

import numpy as np
import trimesh

import containment_geometry as geometry


class ContainmentTests(unittest.TestCase):
    def setUp(self):
        outer = geometry.solid(trimesh.creation.box(extents=[24., 12., 34.]))
        void = trimesh.creation.box(extents=[23., 8., 30.])
        void.apply_translation([2.5, 0, 0])
        self.housing = geometry.mesh_from(outer - geometry.solid(void))
        self.mating = trimesh.creation.box(extents=[19., 6., 28.])
        self.candidates = geometry.locate_cavities(self.housing)

    def test_detects_supported_open_cavity_without_B(self):
        self.assertTrue(self.candidates)
        self.assertEqual(self.candidates[0]['supported_wall_directions'], 5)
        self.assertFalse(self.candidates[0]['B_used_for_location'])

    def test_filled_block_and_closed_bubble_rejected(self):
        block = trimesh.creation.box(extents=[24., 12., 34.])
        self.assertFalse(geometry.locate_cavities(block))
        bubble = geometry.mesh_from(geometry.solid(block) - geometry.solid(trimesh.creation.box(extents=[20., 8., 30.])))
        self.assertFalse(geometry.locate_cavities(bubble))

    def test_containment_search(self):
        records, best = geometry.search(self.housing, self.mating, self.candidates[0])
        self.assertIsNotNone(best)
        self.assertTrue(best[1]['static_pass'])
        self.assertLessEqual(len(records), 648)
        self.assertEqual(len(geometry.proper_axis_rotations()), 24)

    def test_separated_parts_not_called_assembled(self):
        report, _ = geometry.evaluate(self.housing, self.mating, self.candidates[0], np.eye(3), np.array([100., 0., 0.]))
        self.assertEqual(report['full_B_overlap_mm3'], 0)
        self.assertFalse(report['static_pass'])

    def test_full_B_collision_and_oversized_part_rejected(self):
        large = trimesh.creation.box(extents=[22., 10., 32.])
        report, _ = geometry.evaluate(self.housing, large, self.candidates[0], np.eye(3), np.zeros(3))
        self.assertGreater(report['full_B_overlap_mm3'], 0)
        self.assertFalse(report['static_pass'])


if __name__ == '__main__':
    unittest.main()
