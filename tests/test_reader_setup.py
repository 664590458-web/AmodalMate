"""A reader snapshot binds a local case; it is neither shared qualification nor permission to spend."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/core"))
from pipeline_core import example_release as example
from pipeline_core.storage import save, digest, read


class ExampleReleaseTests(unittest.TestCase):
    def test_package_release_is_complete(self):
        files = example.source_contract()
        self.assertIn("pipeline_core/__main__.py", example.core_files(files))
        self.assertIn("tools/prepare_run.py", files)
        self.assertFalse(
            any(
                k.endswith(
                    ("/continue_legacy_runtime_v1.py", "/continue_after_mm_fix_v1.py")
                )
                for k in files
            )
        )

    def test_snapshot_rejects_stale_sources_inputs_other_run_and_tampered_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root / "native"
            inventory = root / "configs/reader_sources.json"
            file = "runtime/core/pipeline_core/__main__.py"
            code = root / file
            code.parent.mkdir(parents=True)
            code.write_text("# fixture\n")
            save(inventory, dict(version=example.VERSION, files={file: digest(code)}))
            inputs = {"A": {"image": "fixture"}, "B": {"mesh": "fixture"}}
            save(
                root / "configs/example_case.json",
                dict(id="joint_set_15918", case_id="sample", input_sha256=inputs),
            )
            run = native / "runs/test_v1"
            batch = native / "batches/test_v1"
            save(run / "inputs.json", inputs)
            save(run / "release.json", {"files": {}})
            save(
                run / "spec.json",
                dict(
                    case_id="sample",
                    imports={},
                    GT_for_prediction=False,
                    resource_limits={"model_requests": 1},
                ),
            )
            save(
                batch / "plan.json",
                dict(
                    cases=[
                        dict(
                            run_name="test_v1",
                            source_joint="joint_set_15918",
                            source_split="train",
                        )
                    ],
                    resource_limits={"model_requests": 1},
                ),
            )
            with patch.multiple(
                example, CHECKOUT=root, NATIVE=native, INVENTORY=inventory
            ):
                frozen = example.stage(run, batch)
                self.assertFalse(example.verify(frozen, run)["publishable"])
                with self.assertRaisesRegex(ValueError, "scope changed"):
                    example.verify(frozen, run.with_name("other"))
                code.write_text("changed")
                with self.assertRaisesRegex(ValueError, "source differs"):
                    example.verify(frozen, run)
                code.write_text("# fixture\n")
                save(run / "inputs.json", {})
                with self.assertRaisesRegex(ValueError, "approved example"):
                    example.verify(frozen, run)
                save(run / "inputs.json", inputs)
                bad = frozen / "pipeline_core/__main__.py"
                bad.chmod(0o600)
                bad.write_text("changed")
                with self.assertRaises(ValueError):
                    example.verify(frozen, run)
