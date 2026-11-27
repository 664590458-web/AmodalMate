import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lookup import relevance


class LookupTests(unittest.TestCase):
    def test_real_agent_symptom_variants_find_existing_backing_lesson(self):
        root = Path(__file__).resolve().parents[1]
        entries = json.loads((root / 'memory/assembly/catalog.json').read_text())['methods']
        lesson = next(row for row in entries if row['id'] == 'bounded_envelope_edit_is_not_minimal_repair')
        score, reason = relevance(['thin_backing_perforation', 'spherical_socket_local_repair'], lesson)
        self.assertGreater(score, 0)
        self.assertIn('backing', reason)

    def test_missing_exact_tags_is_not_missing_prior_radial_method(self):
        root = Path(__file__).resolve().parents[1]
        entries = json.loads((root / 'memory/assembly/catalog.json').read_text())['methods']
        lesson = next(row for row in entries if row['id'] == 'learned_36af9253f2f25c4167b4')
        self.assertGreater(relevance(['undersized_socket_radius', 'strict_radial_and_collision_tolerance'], lesson)[0], 0)

    def test_unrelated_generic_repairs_do_not_match(self):
        entry = dict(tags=['texture_color'], conditions='Visible image color consistency', description='Maintain hue')
        self.assertEqual(relevance(['spherical_socket_repair'], entry)[0], 0)
        self.assertEqual(relevance(['current_geometry_repair'], entry)[0], 0)


if __name__ == '__main__':
    unittest.main()
