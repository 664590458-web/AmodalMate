from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from backend import Backend
from common import HERE, manifest


class FreshSolidRetryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'runs')
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        (directory / 'input_A').mkdir()
        (directory / 'input_A/observation.json').write_text('{}')
        self.upstream = dict(id='scale_000', stage='scale', status='accepted', dependencies={}, operation='default')
        self.previous = dict(id='solid_000', stage='solid', status='rejected',
            dependencies={'scale': 'scale_000'}, operation='default')
        self.attempt = dict(id='solid_001', stage='solid', dependencies={'scale': 'scale_000'}, operation='default')
        state = SimpleNamespace(directory=directory, spec=dict(case_id='fixture', intent='unchanged'),
            data=dict(attempts=[self.upstream, self.previous, self.attempt]))
        self.backend = Backend(state)
        for attempt in (self.upstream, self.previous):
            root = self.backend.root(attempt)
            (root / 'outputs/scale_then_axis_v1').mkdir(parents=True)
            (root / 'outputs/scale_then_axis_v1/scale.json').write_text('{"scale":1}')
        stale = self.backend.root(self.previous) / 'outputs/solid_repair_v2'
        stale.mkdir()
        for filename in ('raw.npz', 'filled_voxels.npz', 'gpu_job.json'):
            (stale / filename).write_text('historical artifact: ' + filename)
        self.original = {attempt['id']: manifest(self.backend.root(attempt))
            for attempt in (self.upstream, self.previous)}

    def test_default_retry_uses_upstream_without_old_gpu_markers(self):
        root = self.backend.prepare(self.attempt)
        self.assertFalse((root / 'outputs/solid_repair_v2').exists())
        self.assertEqual((root / 'outputs/scale_then_axis_v1/scale.json').read_text(), '{"scale":1}')
        self.assertEqual((root / 'inputs/observation.json').read_text(), '{}')

    def test_historical_successful_or_failed_artifacts_are_unchanged(self):
        self.backend.prepare(self.attempt)
        for attempt in (self.upstream, self.previous):
            self.assertEqual(manifest(self.backend.root(attempt)), self.original[attempt['id']])

    def test_authored_edit_keeps_its_previous_mesh(self):
        self.attempt['operation'] = 'novel'
        root = self.backend.prepare(self.attempt)
        self.assertTrue((root / 'outputs/solid_repair_v2/raw.npz').exists())

    def test_reinspection_preserves_completed_output(self):
        self.attempt['operation'] = 'reinspect'
        root = self.backend.prepare(self.attempt)
        self.assertTrue((root / 'outputs/solid_repair_v2/filled_voxels.npz').exists())

    def test_known_method_preserves_its_source(self):
        self.attempt['operation'] = 'known'
        root = self.backend.prepare(self.attempt)
        self.assertTrue((root / 'outputs/solid_repair_v2/raw.npz').exists())

    def test_same_attempt_cannot_be_prepared_twice(self):
        self.backend.prepare(self.attempt)
        with self.assertRaises(FileExistsError):
            self.backend.prepare(self.attempt)


if __name__ == '__main__':
    unittest.main()
