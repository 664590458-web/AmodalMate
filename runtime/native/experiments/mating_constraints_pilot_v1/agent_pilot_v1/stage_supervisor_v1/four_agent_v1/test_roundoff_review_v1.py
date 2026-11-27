import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from common import CPU, HERE, digest, object_hash, read, save
from roundoff_region_v1 import canonical_mesh, check_region
from regions import change_check, mesh_from, solid
import roundoff_review_v1 as policy
import roundoff_worker_v1 as worker


def geometry():
    original = trimesh.creation.box(bounds=[[.123456789, .234567891, .345678912],
        [20.123456789, 30.234567891, 10.345678912]])
    rounded = trimesh.Trimesh(original.vertices.astype(np.float32).astype(np.float64), original.faces, process=False)
    region = dict(status='approved', model_hash='current', region_id='fixture', coordinate_frame='A_native_mm',
        volumes=[dict(type='box', bounds_mm=[[19., 10., 2.], [22., 20., 8.]])])
    return original, rounded, region


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.original, self.rounded, self.region = geometry()

    def check(self, candidate, **kwargs):
        return check_region(self.original, candidate, self.region, 'current', .001, **kwargs)

    def test_raw_pass_has_no_extra_geometry_work(self):
        with patch('roundoff_region_v1.canonical_mesh', side_effect=AssertionError('No fallback needed')):
            result = self.check(self.original.copy())
        self.assertTrue(result['passed'])
        self.assertFalse(result['roundoff_review']['applied'])

    def test_float32_export_passes_with_raw_failure_preserved_and_no_mutation(self):
        before = self.original.vertices.copy(), self.rounded.vertices.copy(), copy.deepcopy(self.region)
        result = self.check(self.rounded)
        self.assertTrue(result['passed'])
        proof = result['roundoff_review']
        self.assertFalse(proof['raw_region_check']['passed'])
        self.assertGreater(proof['raw_region_check']['outside_approved_region_mm3'], 1e-6)
        self.assertTrue(proof['applied'])
        self.assertFalse(proof['geometry_modified'])
        np.testing.assert_array_equal(before[0], self.original.vertices)
        np.testing.assert_array_equal(before[1], self.rounded.vertices)
        self.assertEqual(before[2], self.region)

    def test_mm_unit_roundtrip_is_supported(self):
        candidate = self.rounded.copy()
        candidate.vertices = candidate.vertices / 46.08338393042033 * 46.08338393042033
        self.assertTrue(self.check(candidate)['passed'])

    def test_native_float32_export_uses_frozen_scale(self):
        scale = 46.08338393042033
        candidate = self.original.copy()
        candidate.vertices = (candidate.vertices / scale).astype(np.float32).astype(np.float64) * scale
        result = self.check(candidate, native_scale_mm=scale)
        self.assertTrue(result['passed'])
        self.assertEqual(result['roundoff_review']['representation'], 'float32_native')
        self.assertFalse(self.check(candidate)['passed'])

    def test_supported_inside_edit_and_export_rounding_pass(self):
        cutter = trimesh.creation.box(bounds=[[19.5, 11., 3.], [21., 19., 7.]])
        candidate = mesh_from(solid(self.rounded) - solid(cutter))
        self.assertTrue(self.check(candidate)['passed'])

    def test_real_outside_cut_fails(self):
        cutter = trimesh.creation.box(bounds=[[-1., 11., 3.], [1., 19., 7.]])
        candidate = mesh_from(solid(self.rounded) - solid(cutter))
        self.assertFalse(self.check(candidate)['passed'])

    def test_small_real_outside_displacement_below_length_allowance_fails(self):
        candidate = self.rounded.copy()
        candidate.vertices[candidate.vertices[:, 0] < 1., 0] += .0001
        candidate.vertices = candidate.vertices.astype(np.float32).astype(np.float64)
        self.assertFalse(self.check(candidate)['passed'])

    def test_arbitrary_float64_displacements_are_not_snapped(self):
        candidate = self.rounded.copy()
        candidate.vertices[0, 0] += 1e-9
        result = self.check(candidate)
        self.assertFalse(result['passed'])
        self.assertIn('not float32', result['roundoff_review']['representations'][0]['reason'])

    def test_thin_component_deletion_is_not_numerical_noise(self):
        thin = trimesh.creation.box(bounds=[[25., 0., 0.], [25.00001, 2., 2.]])
        self.original = trimesh.util.concatenate([self.original, thin])
        self.assertFalse(self.check(self.rounded)['passed'])

    def test_representation_cannot_erase_thin_geometry(self):
        thin = trimesh.creation.box(bounds=[[25., 0., 0.], [25.00000001, 2., 2.]])
        with self.assertRaisesRegex(ValueError, 'merge distinct'):
            canonical_mesh(thin, 1., .001)

    def test_representation_cannot_collapse_triangle(self):
        triangle = trimesh.Trimesh(vertices=[[1., 0., 0.], [2., 0., 0.], [1.5, 1e-46, 0.]],
            faces=[[0, 1, 2]], process=False)
        with self.assertRaisesRegex(ValueError, 'collapse or reverse'):
            canonical_mesh(triangle, 1., .001)

    def test_large_coordinate_rounding_exceeds_existing_allowance(self):
        self.original.apply_translation([100000., 100000., 100000.])
        candidate = trimesh.Trimesh(self.original.vertices.astype(np.float32).astype(np.float64), self.original.faces, process=False)
        self.assertFalse(self.check(candidate)['passed'])

    def test_invalid_region_and_uniform_scale_not_overridden(self):
        self.region['status'] = 'invalidated'
        with self.assertRaises(ValueError):
            self.check(self.rounded)
        self.region['status'] = 'approved'
        candidate = self.original.copy()
        candidate.apply_scale(1.01)
        with self.assertRaisesRegex(ValueError, 'Uniform A'):
            self.check(candidate)

    def test_nonfinite_conversion_rejected(self):
        mesh = self.original.copy()
        mesh.apply_translation([1e40, 0., 0.])
        with self.assertRaisesRegex(ValueError, 'not finite'):
            canonical_mesh(mesh, 1., .001)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        import test_method_memory_v1 as fixtures
        fixtures.IntegrationTests.setUp(self)

    def enable_roundoff(self):
        shutil.rmtree(self.directory / 'memory')
        shutil.copytree(self.master, self.directory / 'memory')
        policy.initialize_roundoff(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def test_new_policy_inherits_method_only_and_keeps_thresholds(self):
        before = copy.deepcopy(self.state.spec['numerical'])
        self.enable_roundoff()
        self.assertEqual(self.state.spec['numerical'], before)
        self.assertTrue(self.state.spec['method_memory_v1']['method_only'])
        self.assertTrue(self.state.spec['trellis_shape_review_v1'])
        self.assertFalse(self.state.spec['structure_protection_v1'])
        self.assertIsInstance(self.controller.backend, policy.Backend)
        for name, checksum in read(self.directory / 'release.json')['files'].items():
            self.assertEqual(digest(name), checksum)

    def test_old_run_cannot_use_new_controller(self):
        before = digest(self.directory / 'state.json')
        with self.assertRaisesRegex(ValueError, 'new run'):
            policy.Controller(self.directory)
        self.assertEqual(before, digest(self.directory / 'state.json'))

    def test_running_initializer_rejects_before_upgrade(self):
        self.state.data['transactions'] = [dict(id=0)]
        self.state.commit()
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'historical upgrade'):
            policy.initialize_roundoff(lambda: self.directory)
        self.assertEqual(before, {name: digest(self.directory / name) for name in before})

    def test_foreground_entry_inherits_correct_controller(self):
        with patch.object(sys, 'path', list(sys.path)):
            from ops.confirmed_roundoff_review_v1 import LiveController
        self.assertTrue(issubclass(LiveController, policy.Controller))

    def test_stage_delegation_and_repair_uses_two_processes(self):
        self.enable_roundoff()
        root = self.directory / 'attempts/repair_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        with patch.object(policy.PreviousBackend, 'run_worker', return_value=17) as parent:
            self.assertEqual(self.controller.backend.run_worker(root, dict(stage='assembly')), 17)
            parent.assert_called_once()
        with patch.object(policy.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as process:
            self.assertEqual(self.controller.backend.run_worker(root, dict(stage='repair', operation='default')), 0)
            self.assertEqual(process.call_count, 2)
            jobs = [read(call.args[0][-1]) for call in process.call_args_list]
            self.assertEqual([job['phase'] for job in jobs], ['execute', 'inspect'])
            self.assertEqual(jobs[0]['length_tolerance_mm'], .001)
            self.assertTrue(all('roundoff_worker_v1.py' in call.args[0][2] for call in process.call_args_list))

    def test_policy_tampering_blocks_worker(self):
        self.enable_roundoff()
        self.state.spec[policy.POLICY]['raw_check_first'] = False
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.controller.backend.run_worker(self.directory, dict(stage='repair'))

    def test_failed_execution_does_not_run_inspector(self):
        self.enable_roundoff()
        root = self.directory / 'attempts/repair_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        with patch.object(policy.subprocess, 'run', return_value=SimpleNamespace(returncode=9)) as process:
            self.assertEqual(self.controller.backend.run_worker(root, dict(stage='repair', operation='default')), 9)
            self.assertEqual(process.call_count, 1)

    def test_reinspection_has_no_reexecution(self):
        self.enable_roundoff()
        root = self.directory / 'attempts/repair_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        with patch.object(policy.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as process:
            self.assertEqual(self.controller.backend.run_worker(root, dict(stage='repair', operation='reinspect')), 0)
            self.assertEqual(process.call_count, 1)
            self.assertEqual(read(process.call_args.args[0][-1])['phase'], 'inspect')

    def test_instructions_do_not_expand_upstream_access(self):
        self.enable_roundoff()
        with patch.object(policy.MethodController, 'snapshot', return_value=[dict(content='original')]):
            self.assertEqual(self.controller.snapshot('mm'), [dict(content='original')])
            self.assertEqual(self.controller.snapshot('trellis'), [dict(content='original')])
            self.assertIn(policy.INSTRUCTIONS, self.controller.snapshot('assembly')[0]['content'])
            self.assertIn(policy.INSTRUCTIONS, self.controller.snapshot('global')[0]['content'])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / 'attempts/repair_000/workspace/cases/fixture'
        self.root.mkdir(parents=True)
        self.original, self.rounded, self.region = geometry()
        from test_autonomous import source_mesh
        from adapters import model_hash
        source_mesh(self.root, self.original)
        save(self.root / 'inputs/fixture.json', dict(no_GT=True))
        self.region['model_hash'] = model_hash(self.root)
        np.savez_compressed(self.root / 'inputs/restore_repaired.npz', vertices=self.rounded.vertices, faces=self.rounded.faces)
        save(self.directory / 'spec.json', {policy.POLICY: policy.policy_binding(), 'numerical': dict(length_tolerance_mm=.001)})
        self.settings = dict(root=str(self.root), stage='repair', operation='restore', phase='execute',
            attachment_type='rectangular_channel', region=self.region, v1_collaboration=True,
            run_spec=str(self.directory / 'spec.json'), run_spec_sha256=digest(self.directory / 'spec.json'),
            length_tolerance_mm=.001, **{policy.POLICY: policy.policy_binding(),
                policy.PREPARATION: policy.preparation_binding()})

    def test_independent_real_processes_accept_export_without_mutating_inputs(self):
        paths = [self.root / 'outputs/solid_repair_final/raw.npz', self.root / 'inputs/restore_repaired.npz']
        before = [digest(path) for path in paths]
        for phase in ('execute', 'inspect'):
            job = self.directory / (phase + '.json')
            save(job, dict(self.settings, phase=phase))
            process = subprocess.run([CPU, '-B', str(HERE / 'roundoff_worker_v1.py'), '--job', str(job)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        receipt = read(self.root / 'inspection/receipt.json')
        self.assertTrue(receipt['hard_pass'], receipt)
        self.assertTrue(receipt['repair_comparison']['region_check']['roundoff_review']['applied'])
        self.assertEqual(before, [digest(path) for path in paths])
        self.assertEqual(digest(paths[1]), digest(self.root / 'outputs/stage_repair/repaired.npz'))

    def test_independent_inspection_rejects_outside_edit_even_with_passed_summary(self):
        candidate = self.rounded.copy()
        candidate.vertices[candidate.vertices[:, 0] < 1., 0] += .01
        np.savez_compressed(self.root / 'outputs/stage_repair/repaired.npz', vertices=candidate.vertices, faces=candidate.faces)
        save(self.root / 'outputs/stage_repair/results.json', dict(passed=True, candidates=[]))
        save(self.root / 'worker_result.json', dict(completed=True))
        settings = dict(self.settings, phase='inspect', operation='default')
        worker.run(settings)
        receipt = read(self.root / 'inspection/receipt.json')
        self.assertFalse(receipt['hard_pass'])
        self.assertFalse(receipt['checks']['independent_repair_region'])

    def test_length_policy_tampering_and_wrong_stage_rejected(self):
        for change in (dict(length_tolerance_mm=1.), dict(stage='assembly'), {policy.POLICY: {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker.run(dict(self.settings, **change))

    def test_scoped_checker_restored_on_exception(self):
        import adapters
        import repair_comparison
        import stage_worker
        before = adapters.change_check, repair_comparison.change_check
        with patch.object(stage_worker, 'main', side_effect=RuntimeError('fixture')):
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                worker.run(self.settings)
        self.assertEqual(before, (adapters.change_check, repair_comparison.change_check))

    def test_changed_run_spec_is_rejected(self):
        save(self.directory / 'spec.json', dict(numerical=dict(length_tolerance_mm=100.)))
        with self.assertRaisesRegex(ValueError, 'specification changed'):
            worker.run(self.settings)

    def test_independent_inspection_detects_input_drift(self):
        import stage_worker
        def corrupt(settings):
            save(self.root / 'inputs/fixture.json', dict(changed=True))
        with patch.object(stage_worker, 'main', side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, 'inputs or validator version changed'):
                worker.run(dict(self.settings, phase='inspect'))


if __name__ == '__main__':
    unittest.main()
