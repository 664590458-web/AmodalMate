import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
from common import HERE, PROJECT, CPU, digest, read, save
sys.path.insert(0, str(PROJECT / 'experiments/interface_batch_v2/repair_vendor'))
from skimage import measure
import stability_solid_v1 as solid


class VoxelsReady(Exception):
    pass


class SolidTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.library = PROJECT / 'experiments/interface_batch_v2/scripts'

    def original_voxels(self, mesh, root):
        source = root / 'outputs/official_geometry_standard/G4/raw.npz'
        source.parent.mkdir(parents=True)
        np.savez_compressed(source, vertices=mesh.vertices, faces=mesh.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', {'scale_mm_per_model_unit': 17.})
        common = ModuleType('common')
        common.__dict__.update(ROOT=root, save_json=save, read_json=read, digest=digest,
            isolate_prediction=lambda **kwargs: None, sys=sys, os=os, time=time)
        interfaces = ModuleType('interfaces')
        interfaces.topology = lambda mesh: {}
        spec = importlib.util.spec_from_file_location('legacy_voxel_fixture', self.library / 'repair_solid_v2.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'common': common, 'interfaces': interfaces}), \
                patch.object(sys, 'path', list(sys.path)), patch.object(measure, 'marching_cubes', side_effect=VoxelsReady):
            spec.loader.exec_module(module)
            with self.assertRaises(VoxelsReady):
                module.main()
        with np.load(root / 'outputs/solid_repair_v2/filled_voxels.npz') as arrays:
            filled = np.unpackbits(arrays['packed'], count=int(np.prod(arrays['shape']))).reshape(tuple(arrays['shape'])).astype(bool)
            lower = arrays['lower']
        return filled, lower, read(root / 'outputs/solid_repair_v2/voxelization.json')

    def test_original_parity_voxels_equal_bit_for_bit_for_three_shapes(self):
        box = trimesh.creation.box(extents=[.035, .028, .020])
        sphere = trimesh.creation.icosphere(subdivisions=1, radius=.018)
        open_box = box.copy()
        open_box.update_faces(np.arange(len(open_box.faces)) != 0)
        for index, mesh in enumerate((box, sphere, open_box)):
            with self.subTest(index=index):
                expected, lower, stats = self.original_voxels(mesh, self.root / str(index))
                actual, actual_lower, actual_stats = solid.voxelize(mesh, self.root, 17.)
                np.testing.assert_array_equal(expected, actual)
                np.testing.assert_array_equal(lower, actual_lower)
                for key in actual_stats:
                    self.assertEqual(actual_stats[key], stats[key], key)

    def test_active_cells_match_dense_reference(self):
        generator = np.random.default_rng(42)
        filled = generator.random((23, 16, 9)) > .6
        corners = sum(filled[first:22 + first, second:15 + second, third:8 + third].astype(np.uint8)
            for first in (0, 1) for second in (0, 1) for third in (0, 1))
        self.assertEqual(solid.active_cells(filled), int(((corners > 0) & (corners < 8)).sum()))

    def test_workload_routes_without_downsampling_or_certifying(self):
        with self.assertRaises(solid.MeshWorkloadRequiresReview):
            solid.check_workload(self.root, active_cells=solid.MAX_ACTIVE_CELLS + 1)
        report = read(self.root / 'mesh_workload.json')
        self.assertFalse(report['geometry_acceptance'])
        self.assertTrue(report['thresholds_are_computational_only'])
        self.assertFalse(list(self.root.rglob('*.npz')))

    def worker(self, mesh):
        from stability_reliability_v1 import POLICY, policy_binding
        run = self.root / 'run'
        root = run / 'attempts/solid_000/workspace/cases/synthetic'
        source = root / 'outputs/official_geometry_standard/G4/raw.npz'
        source.parent.mkdir(parents=True)
        (root / 'models').mkdir()
        (root.parent / 'repair_vendor').symlink_to(PROJECT / 'experiments/interface_batch_v2/repair_vendor', target_is_directory=True)
        np.savez_compressed(source, vertices=mesh.vertices, faces=mesh.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', {'scale_mm_per_model_unit': 17.})
        save(run / 'spec.json', {POLICY: policy_binding()})
        settings = dict(root=str(root), stage='solid', operation='default', phase='execute', parameters={},
            run_directory=str(run), run_spec_sha256=digest(run / 'spec.json'),
            stability_original_worker='stage_worker.py', **{POLICY: policy_binding()})
        job = root / 'job.json'
        save(job, settings)
        environment = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2',
            PYTHONPATH=str(HERE / 'vendor/controller_http') + ':' + str(PROJECT / 'vendor/python'))
        entry = ('import runpy,sys; import stability_solid_v1 as solid; '
            'solid.prepare_voxels=solid.prepare_voxels_cpu_reference; '
            'sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")')
        environment['PYTHONPATH'] = str(HERE) + ':' + environment['PYTHONPATH']
        result = subprocess.run([CPU, '-B', '-c', entry, str(HERE / 'stability_worker_v1.py'), '--job', str(job)],
            env=environment, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return root

    def test_real_worker_retains_direct_valid_solid_path(self):
        root = self.worker(trimesh.creation.box(extents=[.035, .028, .02]))
        report = read(root / 'outputs/solid_repair_final/repair.json')
        self.assertIn('direct canonical', report['method'])
        self.assertFalse((root / 'outputs/solid_repair_v2').exists())

    def test_cpu_reference_worker_single_extraction_keeps_export_and_boolean_checks(self):
        mesh = trimesh.creation.box(extents=[.035, .028, .02])
        mesh.update_faces(np.arange(len(mesh.faces)) != 0)
        root = self.worker(mesh)
        report = read(root / 'outputs/solid_repair_final/repair.json')
        self.assertTrue(report['intermediate_extraction_skipped'])
        self.assertEqual(report['exact_zero_area_faces'], 0)
        self.assertEqual(report['GLB_exact_zero_area_faces'], 0)
        self.assertTrue(report['boolean_test']['difference_valid'])
        self.assertTrue(report['boolean_test']['intersection_valid'])
        self.assertFalse((root / 'outputs/solid_repair_v2/raw.npz').exists())
        self.assertTrue((root / 'models/A_solid_repaired_final.glb').is_file())
        reference = self.root / 'original_final'
        self.original_voxels(mesh, reference)
        (reference / 'models').mkdir()
        save(reference / 'outputs/solid_repair_v2/repair.json', dict(
            fixed_scale_mm_per_model_unit=17., method='original voxel repair'))
        environment = dict(os.environ, INTERFACE_CASE_ROOT=str(reference), SOLID_VERSION='solid_repair_v2',
            OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', PYTHONPATH=':'.join(map(str, (
                self.library, PROJECT / 'vendor/python', self.library.parent / 'repair_vendor'))))
        result = subprocess.run([CPU, '-B', str(self.library / 'finalize_solid_repair.py')],
            env=environment, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(root / 'outputs/solid_repair_final/raw.npz') as actual, \
                np.load(reference / 'outputs/solid_repair_final/raw.npz') as expected:
            np.testing.assert_array_equal(actual['vertices'], expected['vertices'])
            np.testing.assert_array_equal(actual['faces'], expected['faces'])


if __name__ == '__main__':
    unittest.main()
