"""Installing optional upstream sources must fail closed and must not start a model."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import check
from prepare_mm_backend import prepare


class MMSetupTests(unittest.TestCase):
    def test_wrong_attention_source_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'attention_processor.py'
            source.write_text('not the original source')
            with self.assertRaisesRegex(ValueError, 'diffusers 0.30.2'):
                prepare(root, source, root/'new/backend')
            self.assertFalse((root/'new').exists())

    def test_no_overwrite_even_if_upstream_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                prepare(root/'absent', root/'absent.py', root)

    def test_mm_weights_requires_explicit_paths(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'FLUX_MODEL_PATH'):
            check.main(['mm-weights'])
