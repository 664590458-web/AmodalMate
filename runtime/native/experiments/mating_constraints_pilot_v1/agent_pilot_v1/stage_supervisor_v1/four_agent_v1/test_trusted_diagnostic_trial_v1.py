import copy
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import Backend
from common import HERE, digest, manifest, object_hash, read, save
import resource_budget
import workflow_diagnostics_v1


class TrustedTrials(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix='trusted_trial_', dir=HERE / 'runs'))
        self.addCleanup(shutil.rmtree, self.directory)
        save(self.directory / 'input_B/mesh.json', {'unchanged': True})
        save(self.directory / 'input_A/observed.json', {'observed': True})
        save(self.directory / 'inputs.json', {'A': manifest(self.directory / 'input_A'), 'B': manifest(self.directory / 'input_B')})
        save(self.directory / 'release.json', {'files': {'runtime': 'frozen'}})
        self.root = self.directory / 'diagnostics/diagnostic_000/workspace'
        findings = {'measurements': list(range(30)), 'accepted': False}
        save(self.root / 'B_diagnosis.json', findings)
        self.record = dict(id='diagnostic_000', owner='assembly', status='completed', scope='current',
            B_available=True, independently_verified=True, root=str(self.root), findings=findings,
            result_hash=object_hash(findings), dependency_artifacts=manifest(self.root),
            dependency_basis=dict(kind='trusted_B_local_inspection', B_files=manifest(self.directory / 'input_B'),
                frozen_code=object_hash(read(self.directory / 'release.json')['files'])))
        self.state = SimpleNamespace(directory=self.directory, spec={'workflow_convergence_v1': {}},
            data={'diagnostics': [self.record]}, scope=lambda: 'current')
        self.backend = Backend(self.state)
        gate = patch('backend.b_available', return_value=True)
        gate.start()
        self.addCleanup(gate.stop)

    def test_builtin_evidence_reuses_without_inventing_program(self):
        sources = self.backend.trial_sources('assembly', ['diagnostic_000'])
        self.backend.copy_trials(self.directory / 'copied', sources)
        result = self.backend.read_diagnostic('assembly', 'diagnostic_000')
        self.assertIsNone(result['program'])
        self.assertEqual(read(self.directory / 'copied/trials/diagnostic_000/work/diagnosis.json'), self.record['findings'])
        self.assertFalse((sources[0][1] / 'program.py').exists())

    def test_builtin_details_page_exact_measurements(self):
        result = workflow_diagnostics_v1.read_detail(self.backend, 'assembly', 'diagnostic_000', '/measurements', 12, 5)
        self.assertEqual(result['content'], [12, 13, 14, 15, 16])

    def test_role_scope_and_B_gate_remain_enforced(self):
        with self.assertRaises(PermissionError):
            self.backend.trial_sources('trellis', ['diagnostic_000'])
        self.record['scope'] = 'historical'
        with self.assertRaises(ValueError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])
        with patch('backend.b_available', return_value=False), self.assertRaises(PermissionError):
            self.backend.read_diagnostic('assembly', 'diagnostic_000')

    def test_changed_findings_and_code_are_rejected(self):
        save(self.root / 'B_diagnosis.json', {'changed': True})
        with self.assertRaises(ValueError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])
        save(self.root / 'B_diagnosis.json', self.record['findings'])
        save(self.directory / 'release.json', {'files': {'changed': True}})
        with self.assertRaises(ValueError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])

    def test_symlink_and_changed_export_are_rejected(self):
        sources = self.backend.trial_sources('assembly', ['diagnostic_000'])
        save(sources[0][1] / 'work/diagnosis.json', {'changed': True})
        with self.assertRaises(ValueError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])
        original = self.root / 'B_diagnosis.json'
        original.unlink()
        original.symlink_to(self.directory / 'input_A/observed.json')
        with self.assertRaises(PermissionError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])

    def test_numeric_trial_still_requires_preserved_program(self):
        self.record.pop('dependency_basis')
        self.record.pop('dependency_artifacts')
        with self.assertRaisesRegex(ValueError, 'preserved sandbox program'):
            self.backend.trial_sources('assembly', ['diagnostic_000'])

    def test_standard_bundle_checks_actual_geometry(self):
        source = self.directory / 'current'
        save(source / 'outputs/solid_repair_final/raw.npz', {'mesh': True})
        save(source / 'outputs/scale_then_axis_v1/observation/scale_only.json', {'scale': 1})
        basis = self.record.pop('dependency_basis')
        basis.pop('kind')
        basis.update(parameters={'use_repaired': False}, A_sha256=digest(source / 'outputs/solid_repair_final/raw.npz'),
            scale_sha256=digest(source / 'outputs/scale_then_axis_v1/observation/scale_only.json'), candidates_sha256=None)
        save(self.root / 'diagnosis.json', self.record['findings'])
        self.record.pop('dependency_artifacts')
        self.record.update(assembly_bundle_basis=basis, assembly_bundle_artifacts={'diagnosis.json': digest(self.root / 'diagnosis.json')})
        self.state.next_stage = lambda: 'candidates'
        self.backend.latest_root = lambda stage: source
        self.assertTrue(self.backend.trial_sources('assembly', ['diagnostic_000']))
        save(source / 'outputs/solid_repair_final/raw.npz', {'changed': True})
        with self.assertRaises(ValueError):
            self.backend.trial_sources('assembly', ['diagnostic_000'])

    def test_lineage_generation_budget_is_not_reset(self):
        self.state.spec.update(resource_limits=dict(model_requests=600, reported_tokens=24000000,
            elapsed_seconds=43200, mm_attempts=6, trellis_attempts=6), lineage_usage_v1={'generation_attempts': {'mm': 6}})
        self.state.data.update(attempts=[], transactions=[])
        self.assertEqual(resource_budget.check(self.state, 'mm', operation='default')['observed'], 6)
        self.assertIsNone(resource_budget.check(self.state, 'mm', operation='import'))


if __name__ == '__main__':
    unittest.main()
