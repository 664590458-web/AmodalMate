"""Deployment contracts, without network, package installation, or GPU execution."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('assembly_launcher', Path(__file__).resolve().parents[1]/'main.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = self.root/'work/cases/test/task.json'
        for ctx in (patch.multiple(app, ROOT=self.root, TASK=self.task, CPU=self.root/'venv/bin/python'), patch.dict(os.environ, {}, clear=True)):
            ctx.start(); self.addCleanup(ctx.stop)

    def configuration(self):
        data = self.root/'weights with a space'; data.mkdir()
        lines = [f'{k}="{data}"' for k in app.ASSETS]
        lines += ['AMODAL_MATE_BASE_URL=https://controller.invalid/v1','AMODAL_MATE_MODEL=file-model']
        (self.root/'.env').write_text('\n'.join(lines))
        os.environ.update(AMODAL_MATE_API_KEY='fixture-only', AMODAL_MATE_MODEL='shell-model')

    def test_literal_configuration_shell_precedence(self):
        self.configuration(); env = app.config()
        self.assertEqual(env['AMODAL_MATE_MODEL'], 'shell-model')
        self.assertTrue(all(env[key].endswith('weights with a space') for key in app.ASSETS))
        self.assertEqual(env['AMODAL_MATE_TRELLIS_DEVICE'], '0')
        with (self.root/'.env').open('a') as f: f.write('\nPATH=$(false)\n')
        with self.assertRaisesRegex(ValueError, 'Unknown setting'): app.config()

    def test_install_only_uses_no_controller_settings_and_no_worker(self):
        os.environ['AMODAL_MATE_API_KEY'] = 'fixture-only'
        with patch.object(app.subprocess, 'run') as run, patch.object(app.subprocess, 'Popen') as popen:
            app.start(argparse.Namespace(send=False, starter=False))
        self.assertEqual(run.call_count, 1); self.assertEqual(run.call_args.args[0][-1], 'tools/install.py')
        self.assertNotIn('AMODAL_MATE_API_KEY', run.call_args.kwargs['env']); popen.assert_not_called()

    def test_existing_task_never_replayed(self):
        self.task.parent.mkdir(parents=True)
        with patch.object(app.subprocess, 'run') as run, self.assertRaisesRegex(ValueError, 'replayed'):
            app.start(argparse.Namespace(send=True, starter=False))
        run.assert_not_called()

    def simulate_launch(self, failure=False):
        self.configuration(); commands = []; run_dir = self.root/'native/runs/test'
        pool = self.root/'native/resident_pool_v1'; pool.mkdir(parents=True)
        self.root.joinpath('configs').mkdir();self.root.joinpath('configs/example_defaults.json').write_text('{"execution":{"service_wait_seconds":3}}')
        def invoke(cmd, *, env, **kwargs):
            commands.append(cmd)
            if '--send' in cmd:
                self.assertEqual(env['AMODAL_MATE_API_KEY'], 'fixture-only')
                if failure: raise subprocess.CalledProcessError(2, cmd)
            else:
                self.assertTrue(set(app.PRIVATE).isdisjoint(env))
                if 'tools/install.py' in cmd:
                    wheels = self.root/'work/wheels'; wheels.mkdir(); (wheels/'rtree-1.4.1-test.whl').touch()
                elif 'tools/prepare_run.py' in cmd:
                    self.task.parent.mkdir(parents=True); self.task.write_text(json.dumps({'run':str(run_dir)}))
        worker = Mock(pid=100, **{'poll.return_value':None})
        def serve(cmd, *, env, **kwargs):
            commands.append(cmd);self.assertTrue(set(app.PRIVATE).isdisjoint(env))
            (pool/'host.json').write_text('{"status":"ready"}');return worker
        with patch.object(app.subprocess,'run',side_effect=invoke), patch.object(app.subprocess,'Popen',side_effect=serve), patch.object(app,'owns_host',return_value=True), patch.object(app.os,'kill') as stop:
            if failure:
                with self.assertRaises(subprocess.CalledProcessError):app.start(argparse.Namespace(send=True, starter=True))
            else:app.start(argparse.Namespace(send=True, starter=True))
        self.assertIn('--starter',commands[1]);self.assertIn('--serve-workers',commands[2]);self.assertIn('--send',commands[3]);stop.assert_called_once_with(worker.pid, app.signal.SIGINT);worker.wait.assert_called()

    def test_worker_ready_before_paid_controller(self): self.simulate_launch()
    def test_failed_dispatch_is_not_retried(self): self.simulate_launch(failure=True)
