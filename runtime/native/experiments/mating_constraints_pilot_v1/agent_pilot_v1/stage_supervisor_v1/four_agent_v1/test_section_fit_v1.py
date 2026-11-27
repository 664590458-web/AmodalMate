import sys
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

with patch.object(sys, 'path', list(sys.path)):
    import section_fit_guard_v1 as guard
    import section_fit_trial_v1 as trial
    import stage_workflow_v1 as workflow
    from common import HERE, object_hash, read, save
    from test_stage_workflow_v1 import WorkflowFixture
    from ops import try_section_fit_v1 as launcher


def contract():
    return dict(method=guard.METHOD, origin_mm=[0., 0., 0.], basis_rows=np.eye(3).tolist(),
        source_bounds_mm=[[-1., -2.], [1., 2.]], target_bounds_mm=[[-2., -3.], [2., 3.]],
        evidence_ids=['candidate_000'])


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.box(extents=[4., 6., 10.])
        self.contract = contract()
        self.before = np.array(self.mesh.vertices)
        self.after = guard.mapped_vertices(self.before, self.contract)

    def inspect(self, after=None, faces=None):
        return guard.inspect_arrays(self.before, self.mesh.faces, self.after if after is None else after,
            self.mesh.faces if faces is None else faces, self.contract)

    def test_translated_outer_wall_and_fixed_axis(self):
        result = self.inspect()
        self.assertTrue(result['passed'])
        np.testing.assert_allclose(np.ptp(self.after, axis=0), [6., 8., 10.])
        points = np.array([[1., 0., 4.], [2., 0., 4.], [-1., 0., 4.], [-2., 0., 4.]])
        mapped = guard.mapped_vertices(points, self.contract)
        np.testing.assert_allclose(mapped[:, 0], [2., 3., -2., -3.])
        np.testing.assert_allclose(mapped[:, 2], points[:, 2])

    def test_uniform_scale_rejected(self):
        self.assertFalse(self.inspect(self.before * 1.2)['passed'])

    def test_axial_extension_rejected(self):
        modified = self.after.copy()
        modified[:, 2] *= 1.01
        self.assertFalse(self.inspect(modified)['checks']['axial_coordinates_preserved'])

    def test_cut_or_retessellation_rejected(self):
        self.assertFalse(self.inspect(faces=self.mesh.faces[:-1])['passed'])
        modified = self.after.copy()
        modified[0, 0] += 0.1
        self.assertFalse(self.inspect(modified)['passed'])

    def test_normal_roundoff_allowed(self):
        self.assertTrue(self.inspect(self.after + 1e-9)['passed'])

    def test_invalid_contracts_rejected(self):
        for key, value in [('basis_rows', [[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
                ('target_bounds_mm', [[1, 1], [0, 0]]), ('evidence_ids', []), ('origin_mm', [0, 0, float('nan')])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                guard.validate(dict(self.contract, **{key: value}))

    def test_invalid_output_rejected(self):
        modified = self.after.copy()
        modified[0, 0] = float('nan')
        self.assertFalse(self.inspect(modified)['passed'])

    def test_approval_binds_map_and_original_contract(self):
        region = dict(coordinate_frame='A_native_mm', model_hash='old', volumes=[], evidence_ids=['candidate_000'],
            repair_plan={}, section_fit_contract=self.contract, status='approved')
        region['approved_section_hash'] = guard.approval_hash(region)
        guard.require_approval(region)
        for key, value in [('model_hash', 'new'), ('repair_plan', {'changed': True}),
                ('section_fit_contract', dict(self.contract, target_bounds_mm=[[-3, -3], [3, 3]]))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                guard.require_approval(dict(region, **{key: value}))


class TrialTests(WorkflowFixture):
    def setUp(self):
        super().setUp()
        self.state.spec.update({trial.POLICY: trial.policy_binding(), workflow.ENTRY_POLICY: trial.ENTRY_BINDING})
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()
        self.controller = trial.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    def test_old_entry_rejects_new_trial(self):
        with self.assertRaises(ValueError):
            workflow.Controller(self.directory)

    def test_upstream_edits_and_gpu_blocked_at_backend(self):
        for stage in trial.UPSTREAM:
            for operation in ('default', 'novel', 'known', 'geometry_prior'):
                with self.subTest(stage=stage, operation=operation), self.assertRaises(PermissionError):
                    self.backend.execute('trellis', stage, operation)
        with self.assertRaises(PermissionError):
            self.backend.execute('mm', 'mm', 'import')

    def test_only_explicit_import_passes_to_original_backend(self):
        with patch.object(workflow.Backend, 'execute', return_value={'called': True}) as original:
            result = self.backend.execute('trellis', 'solid', 'import')
        self.assertTrue(result['called'])
        self.assertEqual(original.call_args.args[:3], ('trellis', 'solid', 'import'))

    def test_repair_requires_section_approval(self):
        with self.assertRaises(ValueError):
            self.backend.execute('assembly', 'repair', 'approved')

    def test_package_dispatch_keeps_trial_guard(self):
        with patch.object(workflow.stage_work_package_v1, 'execute', return_value={}) as package:
            self.controller.execute('trellis', 'execute_stage', {'operation': 'work_package'})
        self.assertEqual(package.call_args.args[-1], self.controller.execute)

    def test_new_inspector_cannot_overwrite_original_failure(self):
        root = self.directory / 'inspection_fixture'
        save(root / 'inspection/receipt.json', dict(hard_pass=False, checks={'original_collision': False}, evidence={}))
        with patch.object(workflow.Backend, 'run_worker', return_value=0), \
                patch.object(guard, 'inspect_root', return_value={'passed': True}):
            self.backend.run_worker(root, {'stage': 'repair', 'region': {}})
        receipt = read(root / 'inspection/receipt.json')
        self.assertFalse(receipt['hard_pass'])
        self.assertFalse(receipt['checks']['original_collision'])
        self.assertTrue(receipt['checks']['approved_section_mapping'])

    def test_new_inspector_failure_blocks_original_pass(self):
        root = self.directory / 'inspection_fixture'
        save(root / 'inspection/receipt.json', dict(hard_pass=True, checks={'original_structure': True}, evidence={}))
        with patch.object(workflow.Backend, 'run_worker', return_value=0), \
                patch.object(guard, 'inspect_root', side_effect=ValueError('stale mapping')):
            self.backend.run_worker(root, {'stage': 'repair', 'region': {}})
        receipt = read(root / 'inspection/receipt.json')
        self.assertFalse(receipt['hard_pass'])
        self.assertTrue(receipt['checks']['original_structure'])

    def test_activation_preserves_cumulative_budget_and_cannot_repeat(self):
        self.state.data.update(status='prepared_section_fit', transactions=[{'started_at': 100.}])
        self.state.spec['resource_limits'] = dict(model_requests=65, reported_tokens=2001000,
            elapsed_seconds=3600, mm_attempts=2, trellis_attempts=2)
        self.state.spec[launcher.GRANT] = dict(allowance=launcher.ALLOWANCE)
        save(self.directory / 'agents/assembly/api_ledger.json', [{'usage': {'total_tokens': 1000}}])
        self.assertTrue(launcher.activate(self.state, now=20000.))
        self.assertEqual(self.state.spec['resource_limits']['model_requests'], 65)
        self.assertEqual(self.state.spec['resource_limits']['reported_tokens'], 2001000)
        self.assertEqual(self.state.spec['resource_limits']['elapsed_seconds'], 23500)
        self.assertEqual(self.state.data['transactions'], [{'started_at': 100.}])
        with self.assertRaises(ValueError):
            launcher.activate(self.state, now=21000.)

    def test_prepare_requires_explicit_authorization(self):
        with self.assertRaises(ValueError):
            launcher.prepare(None)


if __name__ == '__main__':
    unittest.main()
