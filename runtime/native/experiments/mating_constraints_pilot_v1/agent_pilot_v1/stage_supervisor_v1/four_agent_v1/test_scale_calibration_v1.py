import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from common import HERE, digest, read, save
import scale_calibration_v1 as calibration
from parameter_contract import validate_parameters, stage_parameters


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        (HERE / 'cache').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=HERE / 'cache')
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.root = self.run / 'attempts/cleanup_000/workspace/cases/toy'
        (self.root / 'inputs').mkdir(parents=True)
        raw = self.root / calibration.RAW
        raw.parent.mkdir(parents=True)
        self.vertices = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], dtype=float)
        self.faces = np.array([[0,1,2],[0,2,3]], dtype=np.int32)
        np.savez_compressed(raw, vertices=self.vertices, faces=self.faces)
        save(self.root / 'inputs/camera.json', dict(projection='orthographic', span_mm=4., resolution=64,
            frame=[[0,1,0],[1,0,0],[0,0,-1]], center_mm=[999,888,777]))
        visible = np.zeros((64,64),np.uint8)
        visible[16:48,16:48] = 255
        Image.fromarray(visible).save(self.root / 'inputs/A_visible_mask.png')
        Image.fromarray(np.zeros_like(visible)).save(self.root / 'inputs/occluder_mask.png')
        Image.fromarray(np.repeat((255-visible)[:,:,None],3,axis=2)).save(self.root / 'inputs/A_visible_white.png')
        (self.root / 'outputs/mm').mkdir()
        Image.open(self.root / 'inputs/A_visible_white.png').save(self.root / 'outputs/mm/A_completed.png')
        self.proposal = dict(schema=calibration.SCHEMA, **calibration.source_binding(self.root),
            scale_mm_per_model_unit=1., observation_rotation_local_to_camera=np.eye(3).tolist(),
            observation_xy_mm=[0.,0.], evidence_ids=['diagnostic_000'], landmarks=[
                dict(name='body_corner',group='body',native_point=[-1,1,0],observed_pixel=[16,16]),
                dict(name='feature_tip',group='feature',native_point=[1,1,0],observed_pixel=[45,16])])

    def state(self):
        return SimpleNamespace(directory=self.run, spec={'case_id':'toy'},
            latest=lambda stage: {'id':'cleanup_000','status':'accepted'} if stage=='cleanup' else None,
            next_stage=lambda:'scale', scope=lambda:'current', data={'diagnostics':[
                dict(id='diagnostic_000',owner='trellis',status='completed',B_available=False,scope='current')]})

    def test_valid_contract_and_default_unchanged(self):
        validate_parameters('scale',calibration.OPERATION,{'proposal':self.proposal})
        validate_parameters('scale','default',{})
        self.assertEqual(stage_parameters('scale')['allowed_keys'],[])
        self.assertEqual(stage_parameters('scale')['optional_calibration']['operation'],calibration.OPERATION)

    def test_nonpositive_nonfinite_and_boolean_scales_rejected(self):
        for value in [0,-1,float('nan'),float('inf'),True,'1']:
            with self.subTest(value=value),self.assertRaises(ValueError):
                calibration.validate(dict(self.proposal,scale_mm_per_model_unit=value))

    def test_reflection_shear_and_nonuniform_matrix_rejected(self):
        for matrix in [np.diag([-1,1,1]),np.diag([1,1,2]),np.array([[1,.1,0],[0,1,0],[0,0,1]])]:
            with self.assertRaises(ValueError):
                calibration.validate(dict(self.proposal,observation_rotation_local_to_camera=matrix.tolist()))

    def test_no_threshold_success_path_or_unknown_field(self):
        for key in ['passed','threshold','B','path','scale_xyz','accepted']:
            with self.subTest(key=key),self.assertRaises(ValueError):
                calibration.validate(dict(self.proposal,**{key:True}))

    def test_operation_is_scale_only_and_closed_parameters(self):
        for stage in ['mm','trellis','repair','assembly']:
            with self.assertRaises(ValueError): validate_parameters(stage,calibration.OPERATION,{'proposal':self.proposal})
        with self.assertRaises(ValueError):
            validate_parameters('scale',calibration.OPERATION,{'proposal':self.proposal,'code':'pass'})

    def test_role_current_stage_and_source_bindings(self):
        state=self.state(); plan={'evidence_ids':['diagnostic_000']}
        calibration.validate_for_state(state,'trellis',{'proposal':self.proposal},plan)
        with self.assertRaises(PermissionError): calibration.validate_for_state(state,'assembly',{'proposal':self.proposal},plan)
        bad=dict(self.proposal,source_mesh_sha256='0'*64)
        with self.assertRaises(ValueError): calibration.validate_for_state(state,'trellis',{'proposal':bad},plan)
        bad=dict(self.proposal,source_observation_sha256='0'*64)
        with self.assertRaises(ValueError): calibration.validate_for_state(state,'trellis',{'proposal':bad},plan)

    def test_hidden_foreign_and_stale_diagnostics_rejected(self):
        for field,value in [('B_available',True),('owner','assembly'),('scope','old'),('status','failed')]:
            state=self.state();state.data['diagnostics'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                calibration.validate_for_state(state,'trellis',{'proposal':self.proposal},{'evidence_ids':['diagnostic_000']})

    def test_plan_must_cite_evidence_and_cannot_replace_code(self):
        with self.assertRaises(ValueError):
            calibration.validate_for_state(self.state(),'trellis',{'proposal':self.proposal},{'evidence_ids':[]})
        with self.assertRaises(ValueError):
            calibration.validate_for_state(self.state(),'trellis',{'proposal':self.proposal},{'evidence_ids':['diagnostic_000']},code='pass')

    def test_projection_matches_analytic_coordinates(self):
        proposal=dict(self.proposal,scale_mm_per_model_unit=2.,observation_xy_mm=[.5,-.5])
        camera,pixels=calibration.project([[1,0,0]],np.zeros(3),proposal,4.,64)
        np.testing.assert_allclose(camera,[[2.5,-.5,0]])
        np.testing.assert_allclose(pixels,[[72,40]])

    def test_full_mesh_metrics_do_not_hide_feature_error(self):
        fit,transfer=calibration.evaluate(self.root,self.proposal,self.root/'test_render')
        metrics=fit['calibration']
        self.assertAlmostEqual(metrics['visible_IoU'],1.)
        self.assertAlmostEqual(metrics['landmark_groups']['body']['rms_px'],0.)
        self.assertAlmostEqual(metrics['landmark_groups']['feature']['rms_px'],3.)
        self.assertEqual(metrics['correspondence_acceptance'],'requires_agent_review')
        self.assertFalse(metrics['correspondences_independently_proven'])
        self.assertIsNone(transfer['relative_scale_spread'])
        self.assertNotIn('observation_xy_mm',transfer)
        self.assertNotIn('observation_rotation_local_to_camera',transfer)

    def test_no_landmarks_reports_unknown_not_zero(self):
        fit,_=calibration.evaluate(self.root,dict(self.proposal,landmarks=[]),self.root/'test_render')
        self.assertEqual(fit['calibration']['landmark_status'],'not_measured')
        self.assertEqual(fit['calibration']['landmark_groups'],{})

    def test_occluded_landmark_rejected(self):
        mask=np.zeros((64,64),np.uint8);mask[16,16]=255
        Image.fromarray(mask).save(self.root/'inputs/occluder_mask.png')
        proposal=dict(self.proposal,**calibration.source_binding(self.root))
        with self.assertRaises(ValueError): calibration.evaluate(self.root,proposal,self.root/'test_render')

    def test_independent_check_preserves_native_mesh_and_frame(self):
        before=digest(self.root/calibration.RAW)
        calibration.execute(self.root,self.proposal)
        result=calibration.inspect(self.root,self.proposal,self.root/'inspection')
        self.assertTrue(all(result['checks'].values()))
        self.assertEqual(digest(self.root/calibration.RAW),before)
        self.assertTrue(all(Path(p).is_file() for p in result['media']))
        np.testing.assert_array_equal(np.load(self.root/calibration.RAW)['vertices'],self.vertices)

    def test_forged_transfer_and_fit_are_rejected(self):
        for filename,key,value in [('scale_only.json','scale_mm_per_model_unit',2.),('fit.json','method','forged')]:
            calibration.execute(self.root,self.proposal)
            path=self.root/calibration.OBS/filename
            data=read(path);data[key]=value;save(path,data)
            with self.subTest(filename=filename),self.assertRaises(ValueError):
                calibration.inspect(self.root,self.proposal,self.root/'inspection')

    def test_proposal_must_match_signed_worker_parameters(self):
        calibration.execute(self.root,self.proposal)
        with self.assertRaises(ValueError):
            calibration.inspect(self.root,dict(self.proposal,scale_mm_per_model_unit=2),self.root/'inspection')

    def test_tampered_source_is_rejected(self):
        calibration.execute(self.root,self.proposal)
        np.savez_compressed(self.root/calibration.RAW,vertices=self.vertices+.1,faces=self.faces)
        with self.assertRaises(ValueError): calibration.inspect(self.root,self.proposal,self.root/'inspection')

    def test_actual_worker_and_inspector_use_separate_processes(self):
        job=self.root/'job.json'
        settings=dict(root=str(self.root),stage='scale',operation=calibration.OPERATION,
            parameters={'proposal':self.proposal},phase='execute',attachment_type='generic',sandbox=str(self.root/'sandbox'))
        for phase in ['execute','inspect']:
            settings['phase']=phase;save(job,settings)
            result=subprocess.run([sys.executable,'-B',str(HERE/'stage_worker.py'),'--job',str(job)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr[-3000:])
        receipt=read(self.root/'inspection/receipt.json')
        self.assertTrue(receipt['hard_pass'])
        self.assertEqual(receipt['evidence']['calibration_verification']['landmark_groups']['feature']['rms_px'],3.)

    def test_new_operation_obeys_existing_no_improvement_guard(self):
        import workflow_bounded_recovery_v1 as bounded
        state=SimpleNamespace(latest=lambda stage:{'id':'scale_000'})
        with patch.object(bounded,'initialize',return_value={}),patch.object(bounded,'terminal',return_value=False),\
                patch.object(bounded,'active_issue',return_value={'consecutive_no_improvement':2,'extra_active':False}):
            with self.assertRaisesRegex(ValueError,'Local repair'):
                bounded.before_begin(state,'scale',calibration.OPERATION,{})


if __name__=='__main__': unittest.main()
