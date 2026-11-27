from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import HERE, read, save
from memory_store import RoleMemory


class RecordTests(unittest.TestCase):
    def test_program_procedure_and_failure_evidence_survive(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            save(root / 'assembly/catalog.json', dict(methods=[]))
            memory = RoleMemory(root, 'assembly')
            record = memory.remember(dict(owner='assembly', stages=['repair'], tags=['radial_fit'],
                description='Adapt a local cavity from current evidence', conditions='Supported current interface',
                exclusions='No old centers or poses', procedure=['Measure current cavity', 'Apply bounded correction', 'Verify fit']),
                dict(attempt='repair_000', hard_pass=False, run='synthetic'), code='print("case-specific proposed method")\n')
            self.assertTrue(Path(record['code_path']).is_file())
            self.assertTrue(record['method_version'])
            self.assertEqual(len(record['failures']), 1)
            detail = memory.detail(record['id'])
            self.assertIn('code_withheld', detail)
            self.assertFalse(detail['evidence_reference']['hard_pass'])
            self.assertEqual(len(detail['procedure']), 3)
            self.assertFalse(detail['executable'])

    def test_real_missed_tags_query_and_evidence_bound_cache(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            catalog = read(ROOT / 'memory/assembly/catalog.json')
            save(root / 'assembly/catalog.json', catalog)
            memory = RoleMemory(root, 'assembly')
            symptoms = ['undersized_socket_radius', 'strict_radial_and_collision_tolerance']
            first = memory.query('repair', symptoms, 'spherical_socket_ball', 'artifact_v1')
            self.assertIn('learned_36af9253f2f25c4167b4', [row['id'] for row in first['methods']])
            self.assertTrue(memory.query('repair', symptoms, 'spherical_socket_ball', 'artifact_v1')['cached'])
            self.assertFalse(memory.query('repair', symptoms, 'spherical_socket_ball', 'artifact_v2')['cached'])
            matches = memory.query('repair', ['unresolved_material_structure'], 'spherical_socket_ball', 'artifact_v3')
            self.assertNotIn('rectangular_relation_and_fit', [row['id'] for row in matches['methods']])


if __name__ == '__main__':
    unittest.main()
