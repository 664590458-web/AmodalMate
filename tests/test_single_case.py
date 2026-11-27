"""Single-case launcher contracts. No GPU, network or dispatch permission required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_single_case as launcher
from pipeline_core import binding, qualification


class SingleCaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.batch = self.root / "batch"
        self.batch.mkdir()
        self.run = self.root / "case"
        self.run.mkdir()
        self.release = self.root / "release"
        (self.batch / "plan.json").write_text("{}")
        (self.batch / "queue_pause.json").write_text('{"paused":true}')

    def test_missing_qualification_never_stages(self):
        with patch.object(launcher, "ROOT", self.root), patch.object(
            qualification, "stage_qualified"
        ) as stage:
            with self.assertRaisesRegex(ValueError, "No qualified release"):
                launcher.qualified_release()
            stage.assert_not_called()
            self.assertFalse((self.root / "work").exists())

    def test_relocated_or_changed_core_rejected(self):
        ident = "f" * 64
        source = self.root / "runtime/core/pipeline_core"
        frozen = self.root / "work/releases/versions" / ident / "pipeline_core"
        for folder in (source, frozen):
            folder.mkdir(parents=True)
            (folder / "__main__.py").write_text("# fixture\n")
        manifest = {
            "files": {
                "pipeline_core/__main__.py": launcher.digest(frozen / "__main__.py")
            },
            "baseline_sources": {},
        }
        with patch.object(launcher, "ROOT", self.root), patch.object(
            binding, "release_record", return_value=manifest
        ) as verify:
            self.assertEqual(launcher.qualified_release(ident), frozen.parent)
            verify.assert_called_once_with(frozen.parent)
            (source / "__main__.py").write_text("# changed\n")
            with self.assertRaisesRegex(ValueError, "do not match"):
                launcher.qualified_release(ident)
            with self.assertRaisesRegex(ValueError, "Invalid qualified release"):
                launcher.qualified_release("../elsewhere")

    def invocation(self, args, exits, complete=False):
        from pipeline_core import provider

        with patch.object(launcher, "bootstrap_native"), patch.object(
            launcher, "case_for", return_value=({}, self.run)
        ), patch.object(
            launcher, "qualified_release", return_value=self.release
        ), patch.object(
            launcher, "bind_case", return_value=self.batch / "permit"
        ), patch.object(
            launcher, "bound", side_effect=exits
        ) as command, patch.object(
            provider, "connection"
        ), patch.object(
            launcher, "case_outcome", return_value={"completion": complete}
        ), patch.dict(
            launcher.os.environ,
            {"AMODAL_MATE_MM_DEVICE": "0", "AMODAL_MATE_TRELLIS_DEVICE": "2"},
        ), redirect_stdout(
            io.StringIO()
        ):
            rc = launcher.main([str(self.batch), *args])
            return rc, [a.args[0] for a in command.call_args_list]

    def test_workers_do_not_inherit_controller_credentials(self):
        with patch.dict(
            launcher.os.environ,
            {
                "AMODAL_MATE_API_KEY": "dummy",
                "HTTP_PROXY": "private",
                "HF_TOKEN": "dummy",
                "FLUX_MODEL_PATH": "/weights",
            },
            clear=True,
        ):
            env = launcher.worker_environment()
        self.assertEqual(env["FLUX_MODEL_PATH"], "/weights")
        self.assertTrue(
            {"AMODAL_MATE_API_KEY", "HTTP_PROXY", "HF_TOKEN"}.isdisjoint(env)
        )

    def test_preflight_does_not_start_or_unpause(self):
        self.assertEqual(self.invocation([], [0]), (0, ["preflight"]))
        self.assertTrue(launcher.read(self.batch / "queue_pause.json")["paused"])
        self.assertFalse((self.batch / "single_case_started.json").exists())

    def test_blocked_preflight_does_not_send(self):
        self.assertEqual(self.invocation(["--send"], [2]), (2, ["preflight"]))
        self.assertTrue(launcher.read(self.batch / "queue_pause.json")["paused"])
        self.assertFalse((self.batch / "single_case_started.json").exists())

    def test_finished_without_accepted_delivery_is_not_success(self):
        self.assertEqual(self.invocation(["--send"], [0, 0]), (2, ["preflight", "run"]))
        self.assertTrue((self.batch / "single_case_started.json").is_file())
        self.assertTrue(launcher.read(self.batch / "queue_pause.json")["paused"])
        with self.assertRaisesRegex(ValueError, "already attempted"):
            self.invocation(["--send"], [])

    def test_bound_preflight_invokes_frozen_interpreter_without_send(self):
        with patch.object(launcher.subprocess, "run") as invoke:
            launcher.bound("preflight", self.batch, self.release, self.batch / "permit")
        args = invoke.call_args.args[0]
        opts = invoke.call_args.kwargs
        self.assertIn("--execute-bound", args)
        self.assertNotIn("--send", args)
        self.assertEqual(opts["cwd"], self.release)


class DevicePlacementTests(unittest.TestCase):
    def setUp(self):
        paths = [str(launcher.NATIVE), str(launcher.NATIVE / 'ops')]
        self.addCleanup(patch.stopall)
        patch.object(sys, 'path', paths + sys.path).start()

    def test_exact_devices_locked_once_without_substitution(self):
        from resident_pool_host_v1 import selected_idle_rows, lock_rows
        from resident_pool_v1 import binding as pool_binding
        idle = [dict(index=i, uuid='GPU-' + i) for i in ('0', '3', '5')]
        one = dict(mm='5', trellis='5')
        split = dict(mm='5', trellis='3')
        self.assertEqual(pool_binding(one)['device_residency'], 'per_job')
        self.assertEqual(pool_binding(split)['device_residency'], 'gpu_weights')
        self.assertEqual(pool_binding(split)['reader_devices'], split)
        self.assertEqual(selected_idle_rows(idle, split), idle[1:])
        self.assertEqual(selected_idle_rows(idle, dict(mm='3', trellis='4')), [])
        rows = selected_idle_rows(idle, one)
        self.assertEqual(rows, idle[-1:])
        with tempfile.TemporaryDirectory() as d:
            held = lock_rows(rows, d)
            try:
                self.assertEqual(len(held), 1)
                self.assertEqual(lock_rows(rows, d), [])
            finally:
                for _, stream in held:
                    stream.close()

    def test_per_job_child_releases_device_before_return(self):
        import os
        import fcntl
        import resident_pool_worker_v1 as worker
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lock = root / 'solid_gpu.lock'
            lock.touch()
            class Engine:
                def __init__(self, role, directory, device_residency):
                    self.role = role
                def warmup(self):
                    with lock.open('rb') as f:
                        try:
                            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            return
                        raise AssertionError('GPU not reserved during model load')
                def audit(self, event, args):
                    pass
                def generate(self, settings, directory):
                    (directory/'worker_result.json').write_text(json.dumps(dict(
                        completed=True, role=self.role, pid=os.getpid())))
            with patch.object(worker, 'GenerationEngine', Engine), patch('gpu_solid_v1.ensure_lock', return_value=lock):
                for role in ('mm','trellis','mm'):
                    parent = worker.PerJobEngine(role, root)
                    result = parent.generate({}, root)
                    self.assertEqual(result['role'], role)
                    self.assertNotEqual(result['pid'], os.getpid())
                    with self.assertRaises(ChildProcessError):
                        os.waitpid(result['pid'], os.WNOHANG)
                    with lock.open('rb') as f:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
