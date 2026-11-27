import copy
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, load, read, save
import resident_generation_v1 as resident
import serial_resident_v1 as policy

batch = load('tested_serial_batch', HERE / 'ops/serial_batch_v1.py')


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(source_joint=f'joint_set_{index:05d}', type=kind, run_name=f'batch_{index}_v1')
            for index, kind in enumerate(('noncircular_socket', 'ball_socket', 'planar_mount'))]
        self.classifications = {row['source_joint']: [dict(primary_type=row['type'], rule_hits=row['type'])] for row in self.cases}
        self.splits = {row['source_joint']: 'train' for row in self.cases}

    def test_three_distinct_allowed_train_types(self):
        batch.validate_cases(self.cases, self.classifications, self.splits)

    def test_excluded_primary_types(self):
        for kind in batch.EXCLUDED:
            cases = copy.deepcopy(self.cases)
            cases[0]['type'] = kind
            with self.assertRaises(ValueError):
                batch.validate_cases(cases, self.classifications, self.splits)

    def test_excluded_secondary_hit(self):
        self.classifications['joint_set_00000'][0]['rule_hits'] += ' | cavity_insert'
        with self.assertRaises(ValueError):
            batch.validate_cases(self.cases, self.classifications, self.splits)

    def test_test_and_validation_are_not_consumed(self):
        for split in ('test', 'mix_test', 'validation'):
            self.splits['joint_set_00000'] = split
            with self.assertRaises(ValueError):
                batch.validate_cases(self.cases, self.classifications, self.splits)

    def test_duplicate_type_or_run_rejected(self):
        for key in ('type', 'run_name', 'source_joint'):
            cases = copy.deepcopy(self.cases)
            cases[1][key] = cases[0][key]
            with self.assertRaises(ValueError):
                batch.validate_cases(cases, self.classifications, self.splits)


class DeviceTests(unittest.TestCase):
    def test_only_idle_sufficient_memory_devices(self):
        rows = [dict(index=str(index), uuid=str(index), used=used, total=total, utilization=util)
            for index, (used, total, util) in enumerate([(0, 40960, 0), (1000, 81920, 0), (0, 81920, 70), (0, 24000, 0)])]
        self.assertEqual([row['index'] for row in batch.idle_devices(rows)], ['0'])

    def test_two_locks_required_and_one_is_released(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = dict(index='0', uuid='zero', used=0, total=40960, utilization=0)
            second = dict(index='1', uuid='one', used=0, total=40960, utilization=0)
            self.assertEqual(batch.reserve_pair([first], root), [])
            held = batch.reserve_pair([first, second], root)
            self.assertEqual(len(held), 2)
            self.assertEqual(batch.reserve_pair([first, second], root), [])
            for row, stream in held:
                stream.close()


class JobTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'cache')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / 'runs/test_v1'
        self.batch = self.root / 'batches/pilot'
        self.workspace = self.directory / 'attempts/mm_000/workspace/cases/test'
        self.workspace.mkdir(parents=True)
        self.job = self.directory / 'attempts/mm_000/worker_job.json'
        save(self.batch / 'plan.json', dict(cases=[dict(run_name='test_v1')]))
        self.spec = dict(case_id='test', generation_authorized=True, serial_resident_v1=dict(batch=str(self.batch),
            plan_sha256=digest(self.batch / 'plan.json'), endpoints=dict(mm='/tmp/test.sock')))
        save(self.directory / 'spec.json', self.spec)
        save(self.directory / 'state.json', dict(status='active', attempts=[dict(id='mm_000', stage='mm', status='running')]))
        save(self.directory / 'release.json', dict(files={}))
        self.settings = dict(root=str(self.workspace), stage='mm', operation='default', phase='execute', parameters=dict(prompt='Complete it.'))
        save(self.job, self.settings)
        self.patch = patch.object(resident, 'HERE', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def validate(self):
        return resident.validate_job(self.job, digest(self.job), 'mm', self.batch, '/tmp/test.sock')

    def test_current_authorized_job(self):
        settings, root = self.validate()
        self.assertEqual(root, self.workspace)

    def test_role_phase_code_and_operation_rejected(self):
        for key, value in [('stage', 'trellis'), ('operation', 'novel'), ('phase', 'inspect'), ('code', 'print(1)')]:
            with self.subTest(key=key):
                save(self.job, dict(self.settings, **{key: value}))
                with self.assertRaises(PermissionError):
                    self.validate()

    def test_existing_partial_or_complete_output_never_replayed(self):
        output = self.workspace / 'outputs/mm'
        output.mkdir(parents=True)
        with self.assertRaises(ValueError):
            self.validate()
        output.rmdir()
        save(self.workspace / 'worker_result.json', dict(completed=False))
        with self.assertRaises(ValueError):
            self.validate()

    def test_paused_attempt_not_generated(self):
        state = read(self.directory / 'state.json')
        state['status'] = 'paused_no_progress'
        save(self.directory / 'state.json', state)
        with self.assertRaises(ValueError):
            self.validate()

    def test_changed_plan_or_endpoint_or_authorization(self):
        for key, value in [('plan_sha256', 'changed'), ('endpoints', dict(mm='other'))]:
            spec = copy.deepcopy(self.spec)
            spec[policy.POLICY][key] = value
            save(self.directory / 'spec.json', spec)
            with self.assertRaises(PermissionError):
                self.validate()
        save(self.directory / 'spec.json', dict(self.spec, generation_authorized=False))
        with self.assertRaises(PermissionError):
            self.validate()

    def test_changed_code_rejected(self):
        save(self.directory / 'release.json', dict(files={str(self.job): 'wrong'}))
        with self.assertRaises(ValueError):
            self.validate()

    def test_symlink_or_foreign_job_rejected(self):
        alias = self.root / 'worker_job.json'
        alias.symlink_to(self.job)
        with self.assertRaises(ValueError):
            resident.validate_job(alias, digest(self.job), 'mm', self.batch, '/tmp/test.sock')
        with self.assertRaises(PermissionError):
            resident.validate_job(self.root / 'foreign/attempts/mm_000/worker_job.json', 'wrong', 'mm', self.batch, '/tmp/test.sock')


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.engine = resident.GenerationEngine('mm', HERE / 'batches/test/services/mm')
        self.engine.current_root = HERE / 'runs/test/attempts/mm_000/workspace/cases/test'

    def test_B_GT_credentials_and_other_run_denied(self):
        for path in [self.engine.current_root / 'inputs/B_full.ply', HERE / 'selection/anything.json',
                HERE / 'runs/other/spec.json', resident.PROJECT.parent / '.codex/auth.json',
                self.engine.paths.CHECKOUT / 'data' / 'anything.json', self.engine.current_root / 'scoring_only/A_true.npz']:
            with self.subTest(path=str(path)), self.assertRaises(PermissionError):
                self.engine.audit('open', (str(path), 'r', os.O_RDONLY))

    def test_current_inputs_and_model_weights_allowed(self):
        for path in [self.engine.current_root / 'inputs/A_visible_white.png',
                self.engine.paths.CHECKOUT / 'weights/trellis2/official_pipeline.json']:
            self.engine.audit('open', (str(path), 'r', os.O_RDONLY))

    def test_writes_limited_to_current_workspace_and_cache(self):
        self.engine.audit('open', (str(self.engine.current_root / 'outputs/image.png'), 'w', os.O_CREAT))
        self.engine.audit('open', (str(self.engine.directory / 'cache/compile.bin'), 'w', os.O_CREAT))
        with self.assertRaises(PermissionError):
            self.engine.audit('open', (str(resident.PROJECT / 'README.md'), 'w', os.O_TRUNC))


class ProtocolTests(unittest.TestCase):
    def test_closed_or_oversized_reply_fails_without_replay(self):
        class Connection:
            def __init__(self, blocks):
                self.blocks = iter(blocks)
            def recv(self, size):
                return next(self.blocks, b'')
        with self.assertRaises(ConnectionError):
            policy.receive(Connection([b'{"completed":']))
        with self.assertRaises(ValueError):
            policy.receive(Connection([b'x' * 65537]))
        self.assertEqual(policy.receive(Connection([b'{"status":', b'"ready"}\n'])), dict(status='ready'))

    def test_backend_routes_generation_only_and_keeps_independent_inspection(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'cache') as temporary:
            directory = Path(temporary)
            root = directory / 'workspace/cases/test'
            root.mkdir(parents=True)
            state = SimpleNamespace(directory=directory, spec=dict(attachment_type='planar_mount', gpu='6',
                serial_resident_v1=dict(endpoints=dict(mm='/tmp/mm.sock', trellis='/tmp/trellis.sock'))), latest=lambda stage: None)
            backend = policy.Backend(state)
            calls = []

            def fake_process(command, *args, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0)

            with patch.object(subprocess, 'run', fake_process):
                result = backend.run_worker(root, dict(stage='mm', operation='default', parameters=dict(prompt='Complete it.')))
            self.assertEqual(result, 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(Path(calls[0][2]).name, 'serial_resident_v1.py')
            self.assertEqual(Path(calls[1][2]).name, 'stage_worker.py')
            self.assertEqual(read(directory / 'inspection_job.json')['phase'], 'inspect')


if __name__ == '__main__':
    unittest.main()
