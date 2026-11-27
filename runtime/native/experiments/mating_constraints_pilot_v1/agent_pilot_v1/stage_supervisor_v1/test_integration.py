from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

from backend import Backend, run_process
from checks import inspect_stage
from contracts import default_contract
from engine import Supervisor
from memory import Memory
from paths import CPU, OLD, ROOT, digest, manifest, read, save


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(dir=ROOT,prefix='integration_')
        self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        self.memory=Memory(self.directory/'memory')

    def session(self,stages):
        contract=default_contract('Synthetic test only; no real reconstruction claim')
        contract['stages']=[row for row in contract['stages'] if row['id'] in stages]
        engine=Supervisor.create(self.directory/'run',contract,self.memory)
        (engine.directory/'input_A').mkdir()
        (engine.directory/'input_B').mkdir()
        (engine.directory/'input_A/prompt.txt').write_text('through-hole')
        save(engine.directory/'inputs.json',dict(case_id='synthetic'))
        return engine,Backend(engine)

    def review(self,engine,stage,passed,tags=None):
        inspection=engine.inspect(stage)
        return engine.review(stage,inspection['inspection_token'],
            {key:passed for key in inspection['rubrics']},tags or [],'Synthetic fixture expected geometry')

    def test_known_shell_real_execution_and_review(self):
        engine,backend=self.session(['cleanup'])
        attempt=engine.begin('cleanup','default',{})
        root=backend.prepare(attempt)
        outer=trimesh.creation.annulus(r_min=1.,r_max=2.,height=1.,sections=128)
        inner=trimesh.creation.annulus(r_min=1.08,r_max=1.92,height=.8,sections=128)
        mesh=trimesh.util.concatenate([outer,inner])
        path=root/'outputs/official_geometry_standard/G4/raw.npz'
        path.parent.mkdir(parents=True)
        np.savez(path,vertices=mesh.vertices,faces=mesh.faces)
        backend.finish(attempt,True)
        issue=self.review(engine,'cleanup',False,['duplicate_shell'])['issue']
        engine.retrieve(issue['id'])
        original=digest(path)
        parameters=dict(reference=dict(axis=[0.,0.,1.],origin_mm=[0.,0.,0.],radius_mm=1.))
        engine.plan_rework(issue['id'],'known','shell_selection_v1',parameters,
            'Two nested independent shell components',['evidence.components'],
            'Use verified outer-shell containment and aperture tests','preservation')
        result=backend.execute('cleanup',parameters,
            issue['id'],'shell_selection_v1')
        self.assertTrue(result['hard_pass'],read(backend.root(engine.latest('cleanup'))/'worker_result.json'))
        self.assertEqual(engine.latest('cleanup')['status'],'awaiting_review')
        self.assertEqual(digest(path),original)
        evidence=engine.inspect('cleanup')['receipt']['evidence']
        self.assertEqual(evidence['components'],1)
        self.assertTrue(self.review(engine,'cleanup',True)['passed'])

    def test_split_repair_and_full_assembly(self):
        engine,backend=self.session(['repair','assembly'])
        mating=trimesh.creation.cylinder(radius=1.,height=8.,sections=256)
        mating.export(engine.directory/'input_B/B_full.ply')
        save(engine.directory/'input_B/B_fit.json',dict(radius_mm=1.,axis=[0.,0.,1.],
            origin_mm=[0.,0.,0.],endpoints_mm=[[0.,0.,-4.],[0.,0.,4.]]))
        attempt=engine.begin('repair','default',{})
        root=backend.prepare(attempt)
        mesh=trimesh.creation.box(extents=[8.,8.,2.])
        source=root/'outputs/solid_repair_final/raw.npz'
        source.parent.mkdir(parents=True)
        np.savez(source,vertices=mesh.vertices,faces=mesh.faces)
        candidate=dict(id='new_bore_00',mesh_source=str(source),source_to_mm=1.,
            missing_bore_hypothesis=True,support_radius_mm=2.,origin_mm=[0.,0.,0.],axis=[0.,0.,1.],
            edit_segment_mm=[-1.1,1.1],wall_segment_mm=[-.9,.9],local_support_verified=True,
            B_used_for_location=False,GT_used=False)
        save(root/'outputs/agent_frozen/candidates.json',dict(candidates=[candidate]))
        job=engine.directory/attempt['id']/'job.json'
        save(job,dict(root=str(root),stage='repair',operation='default',parameters={}))
        code=run_process([CPU,'-B',str(ROOT/'worker.py'),'--job',str(job)],root,
            engine.directory/attempt['id']/'worker.log',120)
        result=backend.finish(attempt,code==0)
        self.assertTrue(result['hard_pass'],(engine.directory/attempt['id']/'worker.log').read_text())
        with self.assertRaisesRegex(ValueError,'Upstream'):
            backend.execute('assembly',{})
        self.assertTrue(self.review(engine,'repair',True)['passed'])
        result=backend.execute('assembly',{})
        current=engine.latest('assembly')
        self.assertTrue(result['hard_pass'],(engine.directory/current['id']/'worker.log').read_text())
        receipt=engine.inspect('assembly')['receipt']
        self.assertLessEqual(receipt['evidence']['total_evaluations'],312)
        self.assertTrue(receipt['media'])
        self.assertTrue(self.review(engine,'assembly',True)['passed'])
        self.assertEqual(engine.state['status'],'complete')

    def test_solid_adapter_exports_without_touching_input(self):
        engine,backend=self.session(['solid'])
        attempt=engine.begin('solid','default',{})
        root=backend.prepare(attempt)
        source=root/'outputs/official_geometry_standard/G4/raw.npz'
        source.parent.mkdir(parents=True)
        mesh=trimesh.creation.box()
        np.savez(source,vertices=mesh.vertices,faces=mesh.faces)
        save(root/'outputs/scale_then_axis_v1/observation/scale_only.json',dict(scale_mm_per_model_unit=10.))
        original=digest(source)
        job=engine.directory/attempt['id']/'job.json'
        save(job,dict(root=str(root),stage='solid',operation='default',parameters={}))
        result=run_process([CPU,'-B',str(ROOT/'worker.py'),'--job',str(job)],root,
            engine.directory/attempt['id']/'worker.log',60)
        self.assertEqual(result,0,(engine.directory/attempt['id']/'worker.log').read_text())
        self.assertEqual(original,digest(source))
        self.assertTrue((root/'models/A_solid_repaired_final.glb').exists())
        self.assertTrue(backend.finish(attempt,True)['hard_pass'])

    def test_actual_sandbox_script_and_isolation(self):
        engine,backend=self.session(['solid'])
        attempt=engine.begin('solid','default',{})
        root=backend.prepare(attempt)
        mesh=trimesh.creation.box()
        source=root/'outputs/solid_repair_final/raw.npz'
        source.parent.mkdir(parents=True)
        np.savez(source,vertices=mesh.vertices,faces=mesh.faces)
        backend.finish(attempt,True)
        issue=self.review(engine,'solid',False,['synthetic_unknown'])['issue']
        engine.retrieve(issue['id'])
        private = self.directory / '.env'
        raw = self.directory / 'source-cad'
        private.touch()
        raw.mkdir()
        code="""import numpy as np
from pathlib import Path
assert not Path(PRIVATE_MARKER).exists()
assert not Path(RAW_MARKER).exists()
assert not Path('/input/inputs/B_fit.json').exists()
data=np.load('/input/outputs/solid_repair_final/raw.npz',allow_pickle=False)
np.savez_compressed('/work/repaired.npz',vertices=data['vertices'],faces=data['faces'])
""".replace('PRIVATE_MARKER', repr(str(private))).replace('RAW_MARKER', repr(str(raw)))
        directory=self.directory/'sandbox_trial'
        directory.mkdir()
        (directory/'program.py').write_text(code)
        save(directory/'job.json',dict(root=str(root),directory=str(directory),stage='solid'))
        result=run_process([CPU,'-B',str(ROOT/'novel_worker.py'),'--job',str(directory/'job.json')],root,
            directory/'worker.log',60)
        self.assertEqual(result,0,(directory/'worker.log').read_text())
        self.assertEqual(read(directory/'sandbox/execution.json')['status'],'executed')
        self.assertTrue((root/'outputs/supervisor_solid_post_edit.json').exists())

    def test_mm_numerical_check_not_semantic_proof(self):
        root=self.directory/'case'
        (root/'inputs').mkdir(parents=True)
        (root/'outputs/mm').mkdir(parents=True)
        image=Image.new('RGB',(16,16),'white')
        for filename in ('A_visible_white.png','A_occluded.png'):
            image.save(root/'inputs'/filename)
        Image.new('L',(16,16),255).save(root/'inputs/occluder_mask.png')
        image.save(root/'outputs/mm/A_completed.png')
        result=inspect_stage(root,'mm',self.directory/'inspection')
        self.assertTrue(result['hard_pass'])
        self.assertTrue(result['evidence']['white_pixels_are_not_proof_of_a_through_hole'])
        self.assertTrue(result['generated_output_is_not_review_acceptance'])

    def test_diagnosis_is_read_only_and_does_not_dismiss_known_method(self):
        engine,backend=self.session(['solid'])
        attempt=engine.begin('solid','default',{})
        root=backend.prepare(attempt)
        mesh=trimesh.creation.box()
        path=root/'outputs/solid_repair_final/raw.npz'
        path.parent.mkdir(parents=True)
        np.savez(path,vertices=mesh.vertices,faces=mesh.faces)
        backend.finish(attempt,True)
        issue=self.review(engine,'solid',False,['ray_miss'])['issue']
        code="""import json
from pathlib import Path
assert not Path('/input/inputs/B_full.ply').exists()
json.dump({'diagnosis':'needs exact rays','static_pass':True},open('/work/diagnosis.json','w'))
"""
        with self.assertRaisesRegex(ValueError,'Retrieve'):
            backend.diagnose(issue['id'],code)
        engine.retrieve(issue['id'])
        before=digest(path)
        result=backend.diagnose(issue['id'],code)
        self.assertFalse(result['stage_acceptance'])
        self.assertFalse(result['method_applicability_override'])
        self.assertEqual(before,digest(path))
        self.assertEqual(engine.latest('solid')['status'],'rejected')
        with self.assertRaisesRegex(ValueError,'Existing remedies'):
            engine.authorize_resolution('solid',issue['id'],'novel')
        with self.assertRaisesRegex(ValueError,'Identical'):
            backend.diagnose(issue['id'],code)

    def test_novel_mm_keeps_original_and_rebinds_roi(self):
        engine,backend=self.session(['mm'])
        original=OLD/'cases/case_085'
        for name in ('A_occluded.png','A_visible_white.png','A_visible_mask.png','occluder_mask.png',
                     'observation.json','trellis_crop_override.json'):
            shutil.copyfile(original/'inputs'/name,engine.directory/'input_A'/name)
        attempt=engine.begin('mm','default',{})
        root=backend.prepare(attempt)
        shutil.copytree(original/'outputs/mm',root/'outputs/mm')
        backend.finish(attempt,True)
        issue=self.review(engine,'mm',False,['blind_recess'])['issue']
        engine.retrieve(issue['id'])
        before=manifest(root/'outputs/mm')
        engine.plan_rework(issue['id'],'novel',None,{},'Identity script is a negative control for provenance',
            ['evidence.white_pixels_are_not_proof_of_a_through_hole'],
            'Execute an identity edit to verify it does not magically pass the target','target_intent')
        code="""from PIL import Image
image=Image.open('/input/outputs/mm/A_completed.png')
image.save('/work/A_completed.png')
"""
        result=backend.novel('mm',issue['id'],code,'Identity edit exercises provenance, not a valid repair','test only')
        current=engine.latest('mm')
        self.assertTrue(result['hard_pass'],(engine.directory/current['id']/'novel.log').read_text())
        self.assertEqual(before,manifest(root/'outputs/mm'))
        new_root=backend.root(current)
        tracking=read(new_root/'outputs/roi_tracking_v1/manifest.json')
        self.assertEqual(tracking['sources']['outputs/mm/A_completed.png'],digest(new_root/'outputs/mm/A_completed.png'))
        self.assertEqual(read(new_root/'outputs/supervisor_mm_post_edit.json')['kind'],'sandbox_post_edit_not_fresh_generation')
        self.assertEqual(current['status'],'awaiting_review')
        self.assertFalse(self.review(engine,'mm',False,['blind_recess'])['passed'])
        with self.assertRaises(ValueError):
            self.memory.require(result['stored_method'])

    def test_trusted_ray_diagnosis_is_not_a_failed_repair_attempt(self):
        engine,backend=self.session(['solid'])
        attempt=engine.begin('solid','default',{})
        root=backend.prepare(attempt)
        mesh=trimesh.creation.box(extents=[2.,2.,2.])
        source=root/'outputs/solid_repair_final/raw.npz'
        source.parent.mkdir(parents=True)
        np.savez(source,vertices=mesh.vertices,faces=mesh.faces)
        backend.finish(attempt,True)
        issue=self.review(engine,'solid',False,['ray_miss'])['issue']
        engine.retrieve(issue['id'])
        result=backend.execute('solid',dict(reference=dict(rays=[dict(origin_mm=[0.,0.,-3.],axis=[0.,0.,1.])])),issue['id'],'exact_ray_recheck_v1')
        self.assertEqual(result['status'],'trusted_diagnostic_completed',result)
        np.testing.assert_allclose(result['receipt']['evidence']['hits_mm'][0],[2.,4.])
        self.assertEqual(len(engine.state['attempts']),1)
        self.assertEqual(engine.state['status'],'active')
        self.assertFalse(result['stage_acceptance'])
        engine.authorize_resolution('solid',issue['id'],'novel')


if __name__=='__main__':
    unittest.main()
