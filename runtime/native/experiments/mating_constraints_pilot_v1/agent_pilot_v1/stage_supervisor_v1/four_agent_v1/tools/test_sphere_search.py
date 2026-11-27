from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import adapters
from common import read, save
from sphere_search import assemble, exact_input_cache
import mating
import numpy as np
import trimesh


class SphereSearchTests(unittest.TestCase):
    def test_cached_numeric_result_matches_uncached_validator(self):
        radius = 3.7
        outer = trimesh.creation.cylinder(radius=5., height=4.8, sections=48)
        outer.apply_translation([0., 0., -1.9])
        housing = mating.mesh_from(mating.solid(outer) - mating.spherical_cutter(radius, [0., 0., 0.]))
        ball = trimesh.creation.icosphere(subdivisions=3, radius=radius)
        feature = dict(center_mm=[0., 0., 0.], radius_mm=radius, opening_axis=[0., 0., 1.])
        expected = mating.evaluate(housing, ball, feature, feature, np.eye(3), np.zeros(3))
        with exact_input_cache() as statistics:
            first = mating.evaluate(housing, ball, feature, feature, np.eye(3), np.zeros(3))
            second = mating.evaluate(housing, ball, feature, feature, np.eye(3), np.zeros(3))
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertTrue(expected['static_pass'])
        self.assertEqual(statistics['support_cache_hits'], 1)

    def test_cache_is_exact_and_restores_validator(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        original = mating.support
        with patch.object(mating, 'support', return_value=dict(passed=False)) as implementation:
            with exact_input_cache() as statistics:
                mating.support(mesh, [0., 0., 0.], 1., [0., 0., 1.])
                mating.support(mesh, [0., 0., 0.], 1., [0., 0., 1.])
                mating.support(mesh, [1e-15, 0., 0.], 1., [0., 0., 1.])
                mating.support(mesh.copy(), [0., 0., 0.], 1., [0., 0., 1.])
            self.assertEqual(implementation.call_count, 3)
            self.assertEqual(statistics['support_cache_hits'], 1)
        self.assertIs(mating.support, original)

    def test_invalid_center_skips_expensive_search_without_fake_collision(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            save(root / 'outputs/agent_frozen/candidates.json', dict(candidates=[dict(id='sphere_00', center_mm=[0., 0., 0.])]))
            pose = dict(candidate_id='sphere_00', A_to_B_R=np.eye(3).tolist(), A_to_B_t_mm=[.1, 0., 0.])
            with patch.object(mating, 'load_B', return_value=(None, dict(center_mm=[0., 0., 0.]))), patch.object(mating, 'assemble') as expensive:
                result = assemble(root, [pose])
            expensive.assert_not_called()
            self.assertFalse(result['passed'])
            self.assertFalse(result['all_records'][0]['collision_evaluated'])
            self.assertNotIn('full_B_overlap_mm3', result['all_records'][0])
            self.assertEqual(read(root / 'outputs/stage_assembly/results.json')['exact_collision_calls'], 0)


if __name__ == '__main__':
    unittest.main()
