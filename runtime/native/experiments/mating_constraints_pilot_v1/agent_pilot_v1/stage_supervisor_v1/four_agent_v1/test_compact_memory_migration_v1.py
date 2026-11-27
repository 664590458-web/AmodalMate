from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import HERE, digest
from knowledge.schema import reference
from method_memory_store_v1 import MethodLibrary, available as old_available
import compact_memory_migration_v1 as migration
import compact_memory_store_v1 as storage
from test_compact_memory_v1 import proposal


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.master, self.staging = self.root / 'master', self.root / 'staging'
        self.source = MethodLibrary(self.master)
        self.source.initialize()
        self.first = self.source.remember('trellis', proposal('Shell checks', 'trellis'), dict(hard_pass=False), 'print("kept")\n')
        self.second = self.source.remember('assembly', dict(proposal(), links=[dict(relation='diagnose', target=reference(self.first))]), {})
        self.revision = self.source.revision()

    def test_complete_migration_preserves_source_and_links(self):
        before = {str(path): digest(path) for path in self.master.rglob('*') if path.is_file()}
        checklist = migration.inventory(self.master)
        result = migration.build(self.master, self.staging, self.revision)
        self.assertEqual((checklist['methods'], result['methods'], result['links']), (2, 2, 1))
        self.assertEqual(before, {str(path): digest(path) for path in self.master.rglob('*') if path.is_file()})
        target = storage.Library(self.staging)
        self.assertEqual(target.record(reference(self.second))['links'][0]['target'], storage.stable_ref(self.first))
        self.assertTrue(target.record(reference(self.first))['validation_summary']['failure_lessons'])

    def test_atomic_switch_removes_old_master_and_rebuild_works(self):
        migration.build(self.master, self.staging, self.revision)
        result = migration.apply(self.master, self.staging, self.revision)
        self.assertTrue(result['switched'])
        self.assertFalse(self.staging.exists())
        self.assertFalse(old_available(self.master))
        self.assertTrue(storage.available(self.master))
        library = storage.Library(self.master)
        checksum = library.revision()
        self.assertEqual(library.rebuild(), checksum)

    def test_failed_post_switch_check_rolls_back(self):
        migration.build(self.master, self.staging, self.revision)
        original = migration.audit
        def audit(root):
            if Path(root) == self.master:
                raise ValueError('Simulated post-switch failure')
            return original(root)
        with patch.object(migration, 'audit', side_effect=audit):
            with self.assertRaisesRegex(ValueError, 'post-switch'):
                migration.apply(self.master, self.staging, self.revision)
        self.assertTrue(old_available(self.master))
        self.assertTrue(storage.available(self.staging))
        self.assertEqual(self.source.revision(), self.revision)

    def test_changed_master_or_staging_rejected_without_switch(self):
        migration.build(self.master, self.staging, self.revision)
        storage.Library(self.staging).remember('assembly', dict(method_ref=reference(self.second), procedure='Unexpected edit'), {})
        with self.assertRaises(ValueError):
            migration.apply(self.master, self.staging, self.revision)
        self.assertTrue(old_available(self.master))
        with self.assertRaisesRegex(ValueError, 'Master changed'):
            migration.apply(self.master, self.staging, 'different')


if __name__ == '__main__':
    unittest.main()
