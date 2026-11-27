"""Protect the file the stage worker loads by path, including in a source-only install."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import unittest

NATIVE = Path(__file__).resolve().parents[1] / 'runtime/native'
ENTRY = 'experiments/short_prompt_full_v1/scripts/pipeline.py'


class SolidEntryTests(unittest.TestCase):
    def test_worker_entry_is_shipped_without_the_old_case_launcher(self):
        spec = importlib.util.spec_from_file_location('solid_entry_fixture', NATIVE / ENTRY)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        self.assertTrue(callable(entry.repair))
        self.assertFalse(hasattr(entry, 'prepare'))
        with self.assertRaisesRegex(RuntimeError, 'configured stage worker'):
            entry.configure()

    def test_executable_repair_function_matches_the_reference(self):
        source = (NATIVE / ENTRY).read_text()
        repair = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'repair')
        self.assertEqual(hashlib.sha256(ast.get_source_segment(source, repair).encode()).hexdigest(), '4c759ca1daa98ac1deac39eb642e3043957c91700949936eb0f11e9ed2456df9')
