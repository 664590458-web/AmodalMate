import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gpu_solid_v1 as gpu
from common import digest, object_hash


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class GPUAdmissionTests(unittest.TestCase):
    def test_free_memory_and_utilization_both_required(self):
        policy = dict(launch_free_mib=32768, maximum_utilization_at_launch=10)
        self.assertTrue(gpu.available(dict(free_mib=32768, utilization_percent=10), policy))
        self.assertFalse(gpu.available(dict(free_mib=32767, utilization_percent=0), policy))
        self.assertFalse(gpu.available(dict(free_mib=80000, utilization_percent=11), policy))

    def test_failed_device_query_is_resource_not_geometry(self):
        with patch.object(gpu.subprocess, 'run', return_value=type('Result', (), {'returncode': 1})()):
            with self.assertRaises(gpu.SolidGPUResourceUnavailable):
                gpu.gpu_status()


class JobBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.run = self.root / 'runs/example'
        self.case = self.run / 'attempts/solid_001/workspace/cases/example'
        self.source = self.case / 'outputs/official_geometry_standard/G4/raw.npz'
        self.scale = self.case / 'outputs/scale_then_axis_v1/observation/scale_only.json'
        write(self.source, {'unchanged': 'mesh'})
        write(self.scale, {'scale_mm_per_model_unit': 1})
        self.policy = dict(sources={'gpu_solid_v1.py': 'frozen-code'}, version='test')
        self.spec = dict(case_id='example', stability_reliability_v1=dict(sources=self.policy['sources']))
        write(self.run / 'spec.json', self.spec)
        write(self.run / 'state.json', dict(spec_hash=object_hash(self.spec)))
        write(self.run / 'release.json', dict(files={str(self.root / 'gpu_solid_v1.py'): 'frozen-code'}))
        self.attempt = self.case.parent.parent.parent / 'worker_job.json'
        write(self.attempt, dict(stage='solid', phase='execute', operation='default'))
        self.job = dict(root=str(self.case), run=str(self.run), policy=self.policy,
            spec_sha256=digest(self.run / 'spec.json'), release_sha256=digest(self.run / 'release.json'),
            source_sha256=digest(self.source), scale_sha256=digest(self.scale))
        self.path = self.case / 'outputs/solid_repair_v2/gpu_job.json'
        write(self.path, self.job)
        self.patches = [patch.object(gpu, 'HERE', self.root), patch.object(gpu, 'binding', return_value=self.policy)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def test_exact_attempt_is_accepted(self):
        self.assertEqual(gpu.validate_job(self.path), self.job)

    def test_changed_source_rejected(self):
        write(self.source, {'changed': 'mesh'})
        with self.assertRaisesRegex(ValueError, 'input binding'):
            gpu.validate_job(self.path)

    def test_mutation_cannot_be_submitted_as_diagnostic(self):
        write(self.attempt, dict(stage='solid', phase='inspect', operation='default'))
        with self.assertRaises(PermissionError):
            gpu.validate_job(self.path)

    def test_wrong_stage_and_authored_operation_rejected(self):
        for payload in [dict(stage='repair', phase='execute', operation='default'),
                dict(stage='solid', phase='execute', operation='novel')]:
            write(self.attempt, payload)
            with self.assertRaises(PermissionError):
                gpu.validate_job(self.path)

    def test_unfrozen_spec_rejected(self):
        write(self.run / 'state.json', dict(spec_hash='changed'))
        with self.assertRaisesRegex(ValueError, 'specification'):
            gpu.validate_job(self.path)

    def test_unbound_implementation_rejected(self):
        write(self.run / 'release.json', dict(files={}))
        with self.assertRaisesRegex(ValueError, 'authorized release'):
            gpu.validate_job(self.path)

    def test_input_symlink_rejected(self):
        self.source.unlink()
        target = self.root / 'outside.npz'
        write(target, {'unchanged': 'mesh'})
        self.source.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'input binding'):
            gpu.validate_job(self.path)

    def test_wrong_job_location_rejected(self):
        wrong = self.case / 'outputs/solid_repair_v2/other.json'
        write(wrong, self.job)
        with self.assertRaises(PermissionError):
            gpu.validate_job(wrong)


if __name__ == '__main__':
    unittest.main()
