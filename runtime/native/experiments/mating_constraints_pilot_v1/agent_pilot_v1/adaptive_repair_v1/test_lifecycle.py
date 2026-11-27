import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common import ROOT, digest, read, save
import registry
from review import check_control
from sandbox import execute
from test_adaptive import ValidatorTests
from validate import validate


class RoundtripTests(unittest.TestCase):
    setUp = ValidatorTests.setUp
    tearDown = ValidatorTests.tearDown

    def test_real_sandbox_mesh_edit_then_independent_validation(self):
        cavity = self.method.cylinder([0.,0.,0.],[0.,0.,1.],.5,[-.4,.4])
        damaged = self.method.from_solid(self.method.solid(self.box)-self.method.solid(cavity))
        np.savez(self.inputs/'solid.npz',vertices=damaged.vertices,faces=damaged.faces)
        code = """import json,numpy as np,trimesh,manifold3d
data=np.load('/input/solid.npz',allow_pickle=False)
def solid(mesh):
 return manifold3d.Manifold(manifold3d.Mesh64(np.array(mesh.vertices,dtype=np.float64),np.array(mesh.faces,dtype=np.uint64)))
mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
tool=trimesh.creation.cylinder(radius=.6,height=1.,sections=256)
result=(solid(mesh)+solid(tool)).to_mesh64()
np.savez_compressed('/work/repaired.npz',vertices=result.vert_properties[:,:3],faces=result.tri_verts)
json.dump({'proposal_id':'proposal_00','method_id':'synthetic_only','rationale':'test'},open('/work/result.json','w'))
"""
        attempt=self.root/'actual_sandbox'
        execution=execute(code,self.inputs,attempt)
        self.assertEqual(execution['status'],'executed',execution)
        result=validate(self.inputs,attempt)
        self.assertEqual(result['status'],'local_support_passed_exploratory',result)
        self.assertGreater(result['added_mm3'],0.)
        self.assertLessEqual(result['outside_edit_mm3'],1e-6)
        self.assertFalse(result['static_pass'])

    def test_fake_success_cannot_override_validator(self):
        np.savez(self.attempt/'work/repaired.npz',vertices=self.box.vertices*2.,faces=self.box.faces)
        (self.attempt/'work/result.json').write_text(json.dumps(dict(proposal_id='proposal_00',static_pass=True,status='accepted')))
        result=validate(self.inputs,self.attempt)
        self.assertEqual(result['status'],'rejected')
        self.assertFalse(result['static_pass'])

    def test_control_rejects_fill_of_true_cavity(self):
        cavity=self.method.cylinder([0.,0.,0.],[0.,0.,1.],.5,[-.4,.4])
        hollow=self.method.from_solid(self.method.solid(self.box)-self.method.solid(cavity))
        code="""import json,numpy as np,trimesh
mesh=trimesh.creation.box(extents=[10.,10.,2.])
np.savez('/work/repaired.npz',vertices=mesh.vertices,faces=mesh.faces)
json.dump({'proposal_id':'proposal_00'},open('/work/result.json','w'))
"""
        self.assertFalse(check_control(code,self.inputs,self.root/'control',hollow,True))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(dir=ROOT/'checks')
        self.root=Path(self.temporary.name)
        self.attempt=self.root/'attempt'
        self.attempt.mkdir()
        (self.attempt/'program.py').write_text("print('test')\n")
        save(self.attempt/'proposal.json',dict(method_id='synthetic_method',conditions='synthetic',contraindications='real',rationale='test'))
        self.mock=patch.object(registry,'ROOT',self.root)
        self.mock.start()

    def tearDown(self):
        self.mock.stop()
        self.temporary.cleanup()

    def test_model_proposal_not_promoted(self):
        result=registry.record(self.attempt,read(self.attempt/'proposal.json'))
        self.assertFalse(result['automatic_reuse_allowed'])
        self.assertEqual(registry.entries()[0]['status'],'provisional_not_automatic')

    def test_static_success_without_controls_not_promoted(self):
        save(self.attempt/'validation.json',dict(status='local_support_passed_exploratory'))
        save(self.attempt/'assembly/result.json',dict(static_pass=True))
        save(self.attempt/'controls/report.json',dict(code_sha256=digest(self.attempt/'program.py'),artifacts={},results={}))
        self.assertFalse(registry.promote(self.attempt)['automatic_reuse_allowed'])

    def test_mismatched_code_refuses_promotion(self):
        save(self.attempt/'controls/report.json',dict(code_sha256='wrong',artifacts={},results={}))
        with self.assertRaisesRegex(ValueError,'code mismatch'):
            registry.promote(self.attempt)


if __name__ == '__main__':
    unittest.main()
