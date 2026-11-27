from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import prepare_memory as prep


def remember(library):
    return library.remember('assembly', dict(stages=['repair'], description='Inspect contact',
        conditions='Current geometry', exclusions='No matching surface', tags=['collision'],
        record_kind='method'), {})


class MemorySetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / 'new-case'

    def case_copy(self, name):
        policy = prep.read(self.output / 'memory_policy.json')[prep.memory.POLICY]
        dest = self.root / name
        identity = prep.memory.copy_initial_snapshot(policy, dest)
        prep.store.verify_snapshot(dest, identity)
        return prep.store.Library(dest)

    def test_empty_start_can_learn_without_sharing(self):
        self.assertEqual(prep.prepare(self.output), 0)
        first = self.case_copy('first')
        self.assertEqual(first.index()['entries'], {})
        remember(first)
        self.assertEqual(len(first.index()['entries']), 1)
        self.assertEqual(self.case_copy('second').index()['entries'], {})
        with self.assertRaises(FileExistsError):
            prep.prepare(self.output)

    def test_bundled_starter_is_readable_and_isolated(self):
        self.assertEqual(prep.prepare(self.output, starter=True), 4)
        first = self.case_copy('first')
        entries = first.index()['entries'].values()
        self.assertCountEqual([e['owner'] for e in entries], ['mm', 'trellis', 'assembly', 'global'])
        for entry in entries:
            record = first.record(entry['ref'], entry['owner'])
            self.assertTrue(record['procedure'])
            self.assertFalse(record['executable'])
            self.assertFalse(record.get('program_relative'))
        remember(first)
        self.assertEqual(len(first.index()['entries']), 5)
        self.assertEqual(len(self.case_copy('second').index()['entries']), 4)
        self.assertEqual(prep.prepare(self.root/'repeat', starter=True), 4)
        self.assertEqual(prep.read(self.output/'manifest.json'), prep.read(self.root/'repeat/manifest.json'))

    def test_external_and_bundled_seed_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, 'either'):
            prep.prepare(self.output, self.root, starter=True)
        self.assertFalse(self.output.exists())

    def test_optional_seed_and_tamper_rejection(self):
        library = prep.store.Library(self.root / 'library')
        library.initialize()
        record = remember(library)
        bundle = self.root / 'curated'
        snapshot = bundle / 'snapshot'
        identity = prep.store.snapshot_from(library, snapshot)
        files = {p.relative_to(snapshot).as_posix(): prep.digest(p)
                 for p in snapshot.rglob('*') if p.is_file()}
        prep.save(bundle / 'manifest.json', dict(files=files, snapshot=identity, methods=1))
        self.assertEqual(prep.prepare(self.output, bundle), 1)
        ref = prep.store.stable_ref(record)
        self.assertEqual(self.case_copy('first').record(ref)['description'], 'Inspect contact')
        (snapshot / 'changes/index.json').write_text('{}')
        with self.assertRaises(ValueError):
            prep.prepare(self.root / 'bad', bundle)
        self.assertFalse((self.root / 'bad').exists())
        self.assertEqual(self.case_copy('second').record(ref)['description'], 'Inspect contact')
