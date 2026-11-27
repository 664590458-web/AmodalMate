import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from config import HERE, digest, read, save
from edit_policy import policy_record, repair_decision
from mating import mesh_from, repair_check, solid
from sphere_runtime import GateController, SphereController


class EditPolicyChecks(unittest.TestCase):
    def test_region_violation_is_diagnostic_not_acceptance(self):
        result = repair_decision(49., 1000., 1.)
        self.assertTrue(result['passed'])
        self.assertFalse(result['legacy_region_would_pass'])
        self.assertFalse(result['fixed_region_enforced'])
        self.assertEqual(result['region_protection_status'], 'disabled_by_user_not_passed')
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_other_limits_are_unchanged(self):
        result = repair_decision(51., 1000., 0.)
        self.assertTrue(result['passed'])
        self.assertFalse(result['legacy_material_would_pass'])
        self.assertIsNone(result['material_budget_pass'])
        self.assertFalse(result['material_budget_enforced'])
        self.assertEqual(result['material_protection_status'], 'disabled_by_user_not_passed')
        self.assertTrue(repair_decision(50., 1000., 0.)['passed'])
        for values in ((float('nan'), 1000., 0.), (1., 0., 0.), (1., 1000., float('inf')), (-1., 1000., 0.), (1., 1000., -1.)):
            with self.assertRaises(ValueError):
                repair_decision(*values)
        policy = policy_record()
        self.assertFalse(policy['B_mutable'])
        self.assertFalse(policy['global_rescale_allowed'])
        self.assertEqual(policy['visible_protection'], 'deferred_not_passed')

    def test_geometry_outside_box_and_read_only_recheck(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix='synthetic_') as temporary:
            root = Path(temporary)
            original = trimesh.creation.box(extents=[10., 10., 10.])
            cutter = trimesh.creation.box(extents=[1., 1., 2.])
            cutter.apply_translation([4.5, 0., 5.])
            modified = mesh_from(solid(original) - solid(cutter))
            for name, mesh in (('solid_repair_final/raw.npz', original), ('stage_repair/repaired.npz', modified)):
                path = root / 'outputs' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, vertices=mesh.vertices, faces=mesh.faces)
            save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
            candidate_path = root / 'outputs/agent_frozen/candidates.json'
            save(candidate_path, dict(candidates=[dict(center_mm=[0., 0., 0.],
                opening_axis=[0., 0., 1.], edit_radius_mm=1., edit_axial_range_mm=[-1., 1.])]))
            original_hashes = {path: digest(path) for path in root.rglob('*') if path.is_file()}
            result = repair_check(root, export_model=False)
            self.assertTrue(result['passed'])
            self.assertAlmostEqual(result['outside_frozen_edit_region_mm3'], 1.)
            self.assertFalse(result['legacy_region_would_pass'])
            self.assertEqual(original_hashes, {path: digest(path) for path in root.rglob('*') if path.is_file()})
            exported = repair_check(root)
            self.assertEqual(result, exported)
            self.assertTrue(Path(exported['candidates'][0]['A_model']).is_file())
            larger_cutter = trimesh.creation.box(extents=[4., 4., 4.])
            larger_cutter.apply_translation([3., 0., 3.])
            larger_edit = mesh_from(solid(original) - solid(larger_cutter))
            np.savez(root / 'outputs/stage_repair/repaired.npz',
                vertices=larger_edit.vertices, faces=larger_edit.faces)
            diagnostic_only = repair_check(root, export_model=False)
            self.assertTrue(diagnostic_only['passed'])
            self.assertGreater(diagnostic_only['changed_fraction'], .05)
            self.assertFalse(diagnostic_only['legacy_material_would_pass'])
            self.assertIsNone(diagnostic_only['material_budget_pass'])
            save(candidate_path, dict(candidates=[]), replace=True)
            with self.assertRaises(ValueError):
                repair_check(root, export_model=False)

    def test_agent_receives_disabled_region_policy(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix='synthetic_') as temporary:
            root = Path(temporary)
            save(root / 'independence.json', dict(external_agent_controls_all_stage_decisions=True))
            controller = object.__new__(SphereController)
            controller.engine = SimpleNamespace(directory=root, contract={}, state=dict(attempts=[dict(id='repair_001')]))
            messages = [dict(content='Independent controller.'), dict(content=[dict(type='input_text', text='{}')])]
            with patch.object(GateController, 'snapshot', return_value=messages):
                snapshot = controller.snapshot()
            body = json.loads(snapshot[1]['content'][0]['text'])
            self.assertFalse(body['current_edit_region_policy']['fixed_region_enforced'])
            self.assertFalse(body['current_edit_region_policy']['material_budget_enforced'])
            self.assertIsNone(body['current_edit_region_policy']['maximum_changed_fraction'])
            self.assertIn('do not reject', body['registered_spherical_adapter']['repair'])
            self.assertIn('Do not pause, regenerate', snapshot[0]['content'])


if __name__ == '__main__':
    unittest.main()
