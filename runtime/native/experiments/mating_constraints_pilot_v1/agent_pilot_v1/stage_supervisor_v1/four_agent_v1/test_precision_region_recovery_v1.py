import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import trimesh

from common import HERE, digest
from precision_region_recovery_v1 import Backend, precision_check, preserved_media
from regions import change_check, mesh_from, solid


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.original = trimesh.creation.box(bounds=np.array([
            [0.123456789, 0.234567891, 0.345678912],
            [20.123456789, 30.234567891, 10.345678912]]))
        self.rounded = trimesh.Trimesh(self.original.vertices.astype(np.float32).astype(np.float64), self.original.faces, process=False)
        self.region = dict(status='approved', model_hash='current', region_id='test', coordinate_frame='A_native_mm',
            volumes=[dict(type='box', bounds_mm=[[19., 10., 2.], [22., 20., 8.]])])

    def check(self, modified, region=None):
        return precision_check(self.original, modified, region or self.region, 'current', .001)

    def test_unchanged_passes_without_precision_override(self):
        result = self.check(self.original.copy())
        self.assertTrue(result['passed'])
        self.assertFalse(result['precision_reconciliation']['applied'])

    def test_exact_float32_roundoff_not_material_edit(self):
        result = self.check(self.rounded)
        proof = result['precision_reconciliation']
        self.assertFalse(proof['raw_region_check']['passed'])
        self.assertGreater(proof['raw_region_check']['outside_approved_region_mm3'], 1e-6)
        self.assertTrue(result['passed'])
        self.assertTrue(proof['applied'])
        self.assertLessEqual(proof['same_precision_region_check']['outside_approved_region_mm3'], 1e-6)
        self.assertFalse(proof['collision_checks_changed'])

    def test_local_approved_edit_with_roundoff(self):
        cutter = trimesh.creation.box(bounds=[[19.5, 11., 3.], [21., 19., 7.]])
        modified = mesh_from(solid(self.rounded) - solid(cutter))
        self.assertTrue(self.check(modified)['passed'])

    def test_real_outside_edit_still_fails(self):
        cutter = trimesh.creation.box(bounds=[[-1., 11., 3.], [1., 19., 7.]])
        modified = mesh_from(solid(self.rounded) - solid(cutter))
        self.assertFalse(self.check(modified)['passed'])

    def test_small_real_outside_edit_not_hidden_by_length_allowance(self):
        modified = self.rounded.copy()
        modified.vertices[modified.vertices[:, 0] < 1., 0] += 0.0001
        self.assertFalse(self.check(modified)['passed'])

    def test_uniform_scale_still_rejected(self):
        modified = self.original.copy()
        modified.apply_scale(1.01)
        with self.assertRaisesRegex(ValueError, 'rescaling'):
            self.check(modified)

    def test_obsolete_region_cannot_be_reconciled(self):
        region = dict(self.region, model_hash='obsolete')
        with self.assertRaisesRegex(ValueError, 'approved region'):
            self.check(self.rounded, region)

    def test_no_global_tolerance_increase_for_coarse_coordinates(self):
        original = self.original.copy()
        original.apply_translation([1e8, 1e8, 1e8])
        failed = dict(passed=False, next_action='revise', outside_approved_region_mm3=1.)
        checker = Mock(return_value=failed)
        result = precision_check(original, original.copy(), self.region, 'current', .001, checker)
        self.assertFalse(result['passed'])
        self.assertEqual(checker.call_count, 1)
        self.assertGreater(result['precision_reconciliation']['baseline_rounding_max_mm'], .001)

    def test_invalid_volume_not_accepted(self):
        modified = trimesh.Trimesh(self.rounded.vertices, self.rounded.faces[:-1], process=False)
        with self.assertRaises(ValueError):
            self.check(modified)


class MediaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.image = self.directory / 'diagnostics/diagnostic_000/sandbox/work/section.png'
        self.image.parent.mkdir(parents=True)
        self.image.write_bytes(b'verified-image')
        self.diagnostic = dict(id='diagnostic_000', owner='assembly', status='completed',
            findings=dict(media=['/work/section.png']), artifact_files={'work/section.png': digest(self.image)})
        self.repair = dict(files={'outputs/stage_repair/repaired.npz': 'same'})
        self.state = SimpleNamespace(directory=self.directory, latest=lambda stage: self.repair,
            data=dict(diagnostics=[self.diagnostic]))
        self.record = dict(source_attempt=copy.deepcopy(self.repair), diagnostic_ids=['diagnostic_000'])

    def test_sandbox_path_maps_to_verified_owned_artifact(self):
        with patch('interface_access.b_available', return_value=True):
            self.assertEqual(preserved_media(self.state, self.record, 'assembly'), [self.image])

    def test_not_exposed_to_mm_trellis_or_global(self):
        with patch('interface_access.b_available', return_value=True):
            for role in ('mm', 'trellis', 'global'):
                self.assertEqual(preserved_media(self.state, self.record, role), [])

    def test_b_permission_required(self):
        with patch('interface_access.b_available', return_value=False):
            self.assertEqual(preserved_media(self.state, self.record, 'assembly'), [])

    def test_changed_repair_invalidates_historical_diagram(self):
        self.repair['files']['outputs/stage_repair/repaired.npz'] = 'changed'
        with patch('interface_access.b_available', return_value=True):
            self.assertEqual(preserved_media(self.state, self.record, 'assembly'), [])

    def test_tampered_media_rejected(self):
        self.image.write_bytes(b'changed')
        with patch('interface_access.b_available', return_value=True), self.assertRaises(ValueError):
            preserved_media(self.state, self.record, 'assembly')

    def test_path_traversal_not_exposed(self):
        self.diagnostic['findings']['media'] = ['/work/../../secret.png', '/other/secret.png']
        with patch('interface_access.b_available', return_value=True):
            self.assertEqual(preserved_media(self.state, self.record, 'assembly'), [])


class EligibilityTests(unittest.TestCase):
    def test_success_or_new_attempt_cannot_reuse_recovery(self):
        for attempt in (None, dict(id='repair_001', status='rejected'), dict(id='repair_000', status='accepted')):
            backend = object.__new__(Backend)
            backend.run = Path('/unused')
            backend.state = SimpleNamespace(latest=lambda stage: attempt)
            with patch('precision_region_recovery_v1.verified_overlay', return_value=dict(source_attempt=dict(id='repair_000'))):
                self.assertFalse(backend.reinspection_option('repair')['available'])


if __name__ == '__main__':
    unittest.main()
