import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import artifact_retention_v1 as retention
from common import HERE, ROLES, digest, read, save
from key_delivery_v1 import Controller, initialize_delivery, policy_binding
from portable_memory_v1 import PortableMemory, export_library


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='retention_test_', dir=HERE / 'runs')
        self.run = Path(self.temporary.name)
        state = dict(status='complete', current={}, attempts=[], versions=[])
        save(self.run / 'spec.json', dict(case_id='sample'))
        for stage, relative in [('mm', 'outputs/mm/A_completed.png'),
                ('trellis', 'outputs/G4/raw.npz'), ('solid', 'outputs/solid_repair_final/raw.npz'),
                ('assembly', 'outputs/stage_assembly/assembly.glb')]:
            identity = stage + '_000'
            root = self.run / 'attempts' / identity / 'workspace/cases/sample'
            artifact = root / relative
            artifact.parent.mkdir(parents=True)
            if artifact.suffix == '.npz':
                np.savez(artifact, vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                    faces=np.array([[0, 1, 2]]))
            else:
                artifact.write_bytes((stage + '-geometry').encode())
            image = root / 'inspection/mesh_views.jpg'
            image.parent.mkdir()
            image.write_bytes(b'image')
            state['current'][stage] = identity
            state['attempts'].append(dict(id=identity, stage=stage, status='accepted',
                files={relative: digest(artifact), 'inspection/mesh_views.jpg': digest(image)},
                receipt=dict(hard_pass=True), review=dict(reason='Recorded original review')))
        save(self.run / 'state.json', state)
        for role in ROLES:
            save(self.run / 'memory' / role / 'catalog.json', dict(methods=[]))
        scratch = self.run / 'diagnostics/diagnostic_000/workspace/copy.npz'
        scratch.parent.mkdir(parents=True)
        scratch.write_bytes(b'repeated temporary mesh' * 50000)

    def tearDown(self):
        self.temporary.cleanup()

    def test_dry_plan_does_not_delete_or_export(self):
        plan = retention.create_plan(self.run)
        self.assertTrue(plan['artifacts'])
        self.assertTrue((self.run / 'diagnostics').exists())
        self.assertFalse((self.run / 'delivery').exists())

    def test_key_outputs_preserved_and_scratch_removed(self):
        controls = {name: digest(self.run / name) for name in ('state.json', 'spec.json')}
        result = retention.compact(self.run)
        self.assertGreater(result['released_bytes'], 0)
        self.assertFalse((self.run / 'attempts').exists())
        self.assertFalse((self.run / 'diagnostics').exists())
        manifest = read(self.run / 'delivery/manifest.json')
        self.assertEqual(retention.verify_delivery(self.run, manifest), result['verified_files'])
        for category in ('mm', 'trellis', 'solid', 'assembly'):
            self.assertTrue(any(row['path'].startswith(category + '/') for row in manifest['files']))
        self.assertTrue(any(row['path'] == 'experience/manifest.json' for row in manifest['files']))
        self.assertTrue((self.run / 'delivery/trellis/model_native_coordinates.glb').is_file())
        self.assertTrue((self.run / 'delivery/solid/model_native_coordinates.glb').is_file())
        for name, checksum in controls.items():
            self.assertEqual(digest(self.run / name), checksum)

    def test_missing_final_assembly_blocks_all_deletion(self):
        (self.run / 'attempts/assembly_000/workspace/cases/sample/outputs/stage_assembly/assembly.glb').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing required'):
            retention.compact(self.run)
        self.assertTrue((self.run / 'diagnostics').exists())

    def test_mm_geometry_inspection_programs_survive_archival(self):
        workspace = self.run / 'attempts/mm_000/workspace/cases/sample'
        state = read(self.run / 'state.json')
        attempt = next(item for item in state['attempts'] if item['id'] == 'mm_000')
        expected = {}
        for name in ('program.py', 'geometry_tools.py'):
            relative = 'outputs/mm/geometry_prior/' + name
            path = workspace / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('preserved_program = True\n')
            expected[relative] = digest(path)
            attempt['files'][relative] = expected[relative]
        save(self.run / 'state.json', state)
        retention.compact(self.run)
        for relative, checksum in expected.items():
            self.assertEqual(digest(self.run / 'delivery/mm' / relative), checksum)

    def test_modified_selected_output_blocks_deletion(self):
        (self.run / 'attempts/trellis_000/workspace/cases/sample/outputs/G4/raw.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'recorded evidence'):
            retention.compact(self.run)
        self.assertTrue((self.run / 'diagnostics').exists())

    def test_active_run_is_protected(self):
        state = read(self.run / 'state.json')
        state['status'] = 'active'
        save(self.run / 'state.json', state)
        with self.assertRaisesRegex(ValueError, 'Active'):
            retention.compact(self.run, abandon=True)

    def test_active_source_dependency_is_protected(self):
        with tempfile.TemporaryDirectory(prefix='retention_active_', dir=HERE / 'runs') as directory:
            dependent = Path(directory)
            save(dependent / 'state.json', dict(status='active'))
            save(dependent / 'source_audit.json', dict(source_run=str(self.run)))
            with self.assertRaisesRegex(ValueError, 'Active'):
                retention.compact(self.run)

    def test_historical_method_reference_is_not_a_runtime_dependency(self):
        with tempfile.TemporaryDirectory(prefix='retention_active_', dir=HERE / 'runs') as directory:
            save(Path(directory) / 'state.json', dict(status='active', histories={'method_example': str(self.run) + '/old'}))
            self.assertNotIn(self.run.name, retention.protected_runs(self.run.parent))

    def test_accounting_ledger_survives_cleanup(self):
        ledger = [dict(usage=dict(total_tokens=123), status='completed')]
        save(self.run / 'agents/mm/api_ledger.json', ledger)
        retention.compact(self.run)
        self.assertEqual(read(self.run / 'agents/mm/api_ledger.json'), ledger)

    def test_paused_requires_abandonment_and_is_not_upgraded(self):
        state = read(self.run / 'state.json')
        state['status'] = 'paused_by_user'
        save(self.run / 'state.json', state)
        with self.assertRaisesRegex(ValueError, 'abandonment'):
            retention.compact(self.run)
        retention.compact(self.run, abandon=True)
        self.assertFalse(read(self.run / 'delivery/summary.json')['complete'])
        self.assertEqual(read(self.run / 'state.json')['status'], 'paused_by_user')

    def test_preferred_version_not_latest_candidate_is_delivered(self):
        state = read(self.run / 'state.json')
        state['preferred_version'] = 'version_000'
        state['versions'] = [dict(id='version_000', eligible=True, assembly_attempt='assembly_000', basis={})]
        state['current']['assembly'] = 'assembly_999'
        save(self.run / 'state.json', state)
        self.assertEqual(retention.create_plan(self.run)['stages']['assembly']['attempt'], 'assembly_000')

    def test_interrupted_prune_is_resumable_and_idempotent(self):
        original = shutil.rmtree
        def interrupt(path, *args, **kwargs):
            if Path(path).name == 'diagnostics':
                raise OSError('simulated interruption')
            return original(path, *args, **kwargs)
        with patch.object(retention.shutil, 'rmtree', side_effect=interrupt):
            with self.assertRaises(OSError):
                retention.compact(self.run)
        self.assertEqual(read(self.run / retention.MARKER)['status'], 'ready_to_prune')
        result = retention.compact(self.run)
        self.assertEqual(result, retention.compact(self.run))

    def test_symlink_storage_root_is_not_removed(self):
        shutil.rmtree(self.run / 'diagnostics')
        (self.run / 'diagnostics').symlink_to(self.run / 'attempts', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            retention.compact(self.run)
        self.assertTrue((self.run / 'attempts').exists())

    def test_archived_controller_rejects_resume(self):
        retention.compact(self.run)
        with self.assertRaisesRegex(ValueError, 'archived'):
            Controller(self.run)


class PortableMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='portable_test_', dir=HERE)
        self.root = Path(self.temporary.name)
        shutil.copytree(HERE / 'memory', self.root / 'memory')
        self.memory = self.root / 'memory'

    def tearDown(self):
        self.temporary.cleanup()

    def test_all_methods_read_without_case_records(self):
        shutil.rmtree(self.memory / 'structured_v1/cases')
        total = 0
        for role in ROLES:
            memory = PortableMemory(self.memory, role)
            for row in memory.structured().index()['entries'].values():
                if row['owner'] != role:
                    continue
                detail = memory.detail(row['ref'])
                self.assertEqual(detail['records_read'], 1)
                self.assertEqual(detail['case_records_read'], 0)
                self.assertNotIn('case_evidence', detail)
                self.assertNotIn('source_reference', detail)
                self.assertNotIn('evidence_reference', detail)
                self.assertFalse(detail['old_case_workspace_required'])
                total += 1
        self.assertGreater(total, 0)

    def test_owner_and_version_checks_remain(self):
        memory = PortableMemory(self.memory, 'mm')
        library = memory.structured()
        foreign = next(row['ref'] for row in library.index()['entries'].values() if row['owner'] == 'assembly')
        with self.assertRaises(PermissionError):
            memory.detail(foreign)
        own = dict(next(row['ref'] for row in library.index()['entries'].values() if row['owner'] == 'mm'))
        own['method_version'] = 'stale'
        with self.assertRaises(ValueError):
            memory.detail(own)

    def test_export_is_self_contained_and_preserves_programs(self):
        output = self.root / 'portable'
        result = export_library(self.memory, output)
        self.assertGreater(sum(result['roles'].values()), 0)
        self.assertTrue(list(output.glob('*/programs/*.py')))
        shutil.rmtree(self.memory)
        for role in ROLES:
            for method in read(output / role / 'methods.json')['methods']:
                if method.get('archived_program'):
                    self.assertTrue((output / role / method['archived_program']).is_file())

    def test_no_legacy_external_program_is_opened(self):
        memory = PortableMemory(self.memory, 'mm')
        entry = dict(id='example', owner='mm', method_version='one', code_path='/absent/old/run/program.py')
        with patch.object(memory, 'lookup', return_value=entry):
            detail = memory.detail('example')
        self.assertIn('code_withheld', detail)


if __name__ == '__main__':
    unittest.main()
