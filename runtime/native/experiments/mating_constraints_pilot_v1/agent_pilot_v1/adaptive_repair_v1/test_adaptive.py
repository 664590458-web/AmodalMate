import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

from common import ROOT, geometry
from sandbox import execute
from validate import checked_mesh, validate


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT/'checks')
        self.root = Path(self.temporary.name)
        self.inputs = self.root/'input'
        self.inputs.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def run_code(self, code, seconds=20):
        return execute(code, self.inputs, self.root/'run', seconds)

    def test_numeric_imports(self):
        result = self.run_code('import numpy,scipy,trimesh,manifold3d; print(trimesh.creation.box().volume)')
        self.assertEqual(result['status'], 'executed', result)
        self.assertIn('1.0', result['stdout'])

    def test_host_credentials_and_inputs_isolated(self):
        (self.inputs/'readonly.txt').write_text('safe')
        private = self.root / '.env'
        raw = self.root / 'source-cad'
        private.touch()
        raw.mkdir()
        result = self.run_code("""import os,socket
from pathlib import Path
assert not Path(PRIVATE_MARKER).exists()
assert not Path(RAW_MARKER).exists()
assert not any('TOKEN' in key or 'API_KEY' in key for key in os.environ)
try:
 Path('/input/readonly.txt').write_text('bad')
 raise AssertionError('writable')
except OSError: pass
try:
 os.fork()
 raise AssertionError('fork allowed')
except OSError: pass
client=socket.socket(); client.settimeout(.1)
assert client.connect_ex(('127.0.0.1',18746)) != 0
print('isolated')
""".replace('PRIVATE_MARKER', repr(str(private))).replace('RAW_MARKER', repr(str(raw))))
        self.assertEqual(result['status'], 'executed', result)
        self.assertEqual((self.inputs/'readonly.txt').read_text(), 'safe')

    def test_timeout(self):
        result = self.run_code('while True: pass', seconds=.5)
        self.assertEqual(result['status'], 'resource_limit')

    def test_symlink_rejected(self):
        result = self.run_code("import os; os.symlink('/input', '/work/result.json')")
        self.assertEqual(result['status'], 'invalid_artifact')


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT/'checks')
        self.root = Path(self.temporary.name)
        self.inputs = self.root/'input'
        self.inputs.mkdir()
        self.attempt = self.root/'attempt'
        (self.attempt/'work').mkdir(parents=True)
        self.method = geometry()
        self.box = trimesh.creation.box(extents=[10.,10.,2.])
        self.proposal = dict(id='proposal_00', origin_mm=[0.,0.,0.],axis=[0.,0.,1.],
            support_radius_proposed_mm=2.,allowed_segment_mm=[-1.1,1.1], observation_hypotheses=[0],observation_error=0.)
        evidence = dict(source_to_mm=1.,proposals=[self.proposal])
        (self.inputs/'evidence.json').write_text(json.dumps(evidence))
        pose = dict(start=0,observation_rotation_local_to_camera=np.eye(3).tolist(),observation_xy_mm=[0.,0.])
        (self.inputs/'observation.json').write_text(json.dumps(dict(candidates=[pose],raw_center_for_observation_only=[0.,0.,0.])))
        (self.inputs/'calibration.json').write_text(json.dumps(dict(resolution=32,span_mm=12.)))
        Image.fromarray(np.full((32,32),255,np.uint8)).save(self.inputs/'mask.png')
        np.savez(self.inputs/'solid.npz',vertices=self.box.vertices,faces=self.box.faces)
        (self.attempt/'work/result.json').write_text(json.dumps(dict(proposal_id='proposal_00',method_id='test',rationale='test')))

    def tearDown(self):
        self.temporary.cleanup()

    def check(self, mesh):
        np.savez(self.attempt/'work/repaired.npz',vertices=mesh.vertices,faces=mesh.faces)
        return validate(self.inputs,self.attempt)

    def test_valid_single_wall(self):
        result = self.check(self.box)
        self.assertEqual(result['status'], 'local_support_passed_exploratory', result)
        self.assertFalse(result['static_pass'])
        self.assertFalse(result['method_promoted'])

    def test_global_scaling_rejected(self):
        changed=self.box.copy(); changed.apply_scale(1.01)
        result=self.check(changed)
        self.assertIn('bounds/scale',result['reason'])

    def test_outside_edit_rejected(self):
        cutter=trimesh.creation.box(extents=[1.,1.,3.]); cutter.apply_translation([3.,0.,0.])
        changed=self.method.from_solid(self.method.solid(self.box)-self.method.solid(cutter))
        result=self.check(changed)
        self.assertIn('outside frozen',result['reason'])

    def test_true_cavity_fails_single_wall(self):
        cavity=trimesh.creation.box(extents=[8.,8.,1.])
        changed=self.method.from_solid(self.method.solid(self.box)-self.method.solid(cavity))
        np.savez(self.inputs/'solid.npz',vertices=changed.vertices,faces=changed.faces)
        result=self.check(changed)
        self.assertIn('4 intersections',result['reason'])

    def test_real_blockage_not_called_bore(self):
        result=self.check(self.box)
        self.assertFalse(result['static_pass'])
        self.assertTrue(result['candidate']['missing_bore_hypothesis'])

    def test_nonfinite_rejected(self):
        changed=self.box.copy(); changed.vertices[0,0]=np.nan
        self.assertIn('Invalid mesh values',self.check(changed)['reason'])

    def test_roi_rejected(self):
        Image.fromarray(np.zeros((32,32),np.uint8)).save(self.inputs/'mask.png')
        self.assertIn('outside A target ROI',self.check(self.box)['reason'])


if __name__ == '__main__':
    unittest.main()
