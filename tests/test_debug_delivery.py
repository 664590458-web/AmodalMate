"""Exercise debug delivery without a GPU, provider, or native geometry installation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

CORE = Path(__file__).resolve().parents[1] / "runtime/core"
sys.path.insert(0, str(CORE))
from pipeline_core import storage
from pipeline_core.controller import Controller


class DebugDeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        here = Path(tmp.name)
        self.run = here / "runs/example"
        # Import the real bundler with just its native IO interface; no inference bootstrap.
        common = SimpleNamespace(
            HERE=here,
            ROLES=(),
            read=storage.read,
            save=storage.save,
            digest=storage.digest,
            object_hash=storage.object_hash,
        )
        spec = importlib.util.spec_from_file_location(
            "tested_retention", CORE / "pipeline_core/retention.py"
        )
        self.ret = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules,
            {
                "common": common,
                "compact_memory_store_v1": SimpleNamespace(export_library=None),
                "compact_memory_runtime_v1": SimpleNamespace(remove_snapshot_tree=None),
            },
        ):
            spec.loader.exec_module(self.ret)
        storage.save(
            self.run / "spec.json",
            {"case_id": "sample", "key_delivery_v1": {"keep_debug": True}},
        )
        stages = {
            "mm": ["outputs/mm/A_completed.png"],
            "trellis": ["outputs/G4/mesh.glb", "inspection/views.jpg"],
            "solid": ["models/solid.glb", "inspection/views.jpg"],
            "assembly": [
                "outputs/stage_assembly/assembly.glb",
                "inspection/assembly_views.jpg",
                "inspection/interface_views.jpg",
            ],
        }
        attempts = []
        for stage, names in stages.items():
            root = self.run / "attempts" / stage / "workspace/cases/sample"
            files = {}
            for name in names:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(name.encode())
                files[name] = storage.digest(p)
            attempts.append(dict(stage=stage, id=stage, status="accepted", files=files))
        storage.save(
            self.run / "state.json",
            dict(status="complete", current={s: s for s in stages}, attempts=attempts),
        )
        self.src = root / "outputs/stage_assembly/assembly.glb"
        self.bundle = self.run / "delivery"
        self.dst = self.bundle / "assembly/outputs/stage_assembly/assembly.glb"

    def test_debug_delivery_is_verified_repeatable_and_not_pruned(self):
        state_hash = storage.digest(self.run / "state.json")
        manifest = self.ret.deliver(self.run)
        self.assertEqual(storage.digest(self.dst), storage.digest(self.src))
        self.assertFalse(self.src.samefile(self.dst))
        self.assertEqual(self.ret.deliver(self.run), manifest)
        self.assertEqual(storage.digest(self.run / "state.json"), state_hash)
        self.assertFalse((self.run / self.ret.MARKER).exists())
        self.dst.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.ret.deliver(self.run)

    def test_tampering_cannot_publish_partial_delivery(self):
        self.src.write_bytes(b"not the reviewed artifact")
        with self.assertRaisesRegex(ValueError, "recorded evidence"):
            self.ret.deliver(self.run)
        self.assertFalse(self.bundle.exists())
        self.assertFalse(list(self.run.glob(".delivery-*")))
        self.assertTrue(self.src.exists())

    def test_incomplete_run_cannot_create_a_manifest(self):
        storage.save(self.run / "state.json", {"status": "active"})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.ret.deliver(self.run)
        self.assertFalse(self.bundle.exists())

    def test_controller_delegates_even_when_keep_debug_is_true(self):
        archive = Mock()
        Controller.archive(
            SimpleNamespace(
                state=SimpleNamespace(
                    directory=self.run, spec=storage.read(self.run / "spec.json")
                ),
                dependencies=SimpleNamespace(archive=archive),
            )
        )
        archive.assert_called_once_with(self.run, already_locked=True)

    def test_non_debug_delivery_still_uses_original_compaction(self):
        storage.save(self.run / "spec.json", {"key_delivery_v1": {"keep_debug": False}})
        with patch.object(self.ret, "compact") as compact:
            self.ret.deliver(self.run)
            compact.assert_called_once_with(self.run, already_locked=True)
