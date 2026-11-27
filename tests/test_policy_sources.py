"""The policy installer only handles verified bytes in an existing deployment directory."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_policy_sources as sources


class PolicySourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.ops = root / 'src', root / 'ops'
        self.src.mkdir(); self.ops.mkdir()
        # If the installer accidentally imports a source, the success test must fail.
        self.data = {n: f'raise AssertionError("do not execute {n}")\n'.encode() for n in ('a.py', 'b.py')}
        manifest = {}
        for name, data in self.data.items():
            (self.src / name).write_bytes(data)
            blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            manifest[name] = (blob, hashlib.sha256(data).hexdigest())
        override = patch.object(sources, 'SOURCES', manifest)
        override.start(); self.addCleanup(override.stop)

    def test_offline_git_and_directory_installs_agree(self):
        subprocess.run(['git', 'init', '-q', str(self.src)], check=True)
        for data in self.data.values():
            subprocess.run(['git', '-C', str(self.src), 'hash-object', '-w', '--stdin'], input=data,
                           capture_output=True, check=True)
        sources.install(git_repo=self.src, destination=self.ops)
        before = {p.name: p.stat().st_ino for p in self.ops.iterdir()}
        sources.install(source_dir=self.src, destination=self.ops)
        sources.check(self.ops)
        self.assertEqual(before, {p.name: p.stat().st_ino for p in self.ops.iterdir()})
        self.assertEqual(self.data, {p.name: p.read_bytes() for p in self.ops.iterdir()})
        self.assertTrue(all(p.stat().st_mode & 0o333 == 0 for p in self.ops.iterdir()))

    def test_missing_git_blob_no_install(self):
        subprocess.run(['git', 'init', '-q', str(self.src)], check=True)
        with self.assertRaisesRegex(ValueError, 'unavailable locally'):
            sources.install(git_repo=self.src, destination=self.ops)
        self.assertEqual(list(self.ops.iterdir()), [])

    def test_wrong_second_file_leaves_destination_empty(self):
        (self.src / 'b.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            sources.install(source_dir=self.src, destination=self.ops)
        self.assertEqual(list(self.ops.iterdir()), [])

    def test_modified_existing_file_or_symlink_not_replaced(self):
        target = self.ops / 'b.py'
        target.write_text('local edit')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            sources.install(source_dir=self.src, destination=self.ops)
        self.assertEqual(target.read_text(), 'local edit')
        target.unlink(); target.symlink_to(self.src / 'b.py')
        with self.assertRaisesRegex(ValueError, 'regular file'):
            sources.install(source_dir=self.src, destination=self.ops)
        self.assertTrue(target.is_symlink())
        self.assertFalse((self.ops / 'a.py').exists())
