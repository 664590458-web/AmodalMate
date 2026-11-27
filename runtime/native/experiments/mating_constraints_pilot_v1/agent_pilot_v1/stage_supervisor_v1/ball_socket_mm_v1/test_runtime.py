from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from diagnostic_tools import validate_reference, zero_area_count
from sphere_runtime import SphereBackend


class RuntimeChecks(unittest.TestCase):
    def test_registered_diagnostic_parameters(self):
        backend = SphereBackend(SimpleNamespace(directory=Path('/tmp')))
        backend.validate_options('repair', 'known', dict(reference=dict(rays=[dict(origin_mm=[0, 0, 0], axis=[0, 0, 1])])))
        backend.validate_options('repair', 'known', {})
        with self.assertRaises(ValueError):
            backend.validate_options('repair', 'default', dict(scale=2))

    def test_invalid_diagnostic_parameters(self):
        for parameters in (dict(source='/secret'), dict(reference=dict(rays=[])),
                dict(reference=dict(rays=[dict(origin_mm=[0, 0, 0], axis=[0, 0, 0])])),
                dict(reference=dict(rays=[dict(origin_mm=[float('nan'), 0, 0], axis=[1, 0, 0])]))):
            with self.assertRaises(ValueError):
                validate_reference(parameters)

    def test_collinear_applicability_uses_current_mesh(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'mesh.npz'
            np.savez(source, vertices=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], faces=[[0, 1, 2]])
            self.assertEqual(zero_area_count(source), 0)
            np.savez(source, vertices=[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], faces=[[0, 1, 2]])
            self.assertEqual(zero_area_count(source), 1)
            np.savez(source, vertices=[[0., 0., 0.]], faces=[[0, 1, 2]])
            with self.assertRaises(ValueError):
                zero_area_count(source)


if __name__ == '__main__':
    unittest.main()
