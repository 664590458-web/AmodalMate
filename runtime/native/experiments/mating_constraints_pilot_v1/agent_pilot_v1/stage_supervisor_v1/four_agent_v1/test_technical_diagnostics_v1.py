import copy
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
import authored_acceptance_executor_v1 as executor
import technical_diagnostics_v1 as technical
import workflow_bounded_recovery_v1 as bounded


def metric(value, passed=True):
    return dict(value=value, passed=passed, unit='mm', A_faces=[0], B_faces=[0])


class RepeatabilityTests(unittest.TestCase):
    def test_17140_recorded_difference_is_numerical_not_a_new_relation_failure(self):
        first={'tilted_pin':{'offset':metric(14.397032311313646,False)}}
        repeated={'tilted_pin':{'offset':metric(14.396998053747694,False)}}
        result=executor.compare_repeatability(first,repeated)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['differences'][0]['difference'],3.425756595198948e-5)
        self.assertTrue(result['differences'][0]['decision_consistent'])

    def test_meaningful_drift_changed_decision_or_support_still_fails(self):
        first={'case':{'m':metric(1.)}}
        for replacement in [metric(1.001),metric(1.,False),dict(metric(1.),A_faces=[1]),metric(float('nan'))]:
            with self.subTest(replacement=replacement):
                self.assertFalse(executor.compare_repeatability(first,{'case':{'m':replacement}})['passed'])

    def test_missing_repeated_measurement_fails(self):
        self.assertFalse(executor.compare_repeatability({'case':{'m':metric(1.)}},{'case':{}})['passed'])


class TechnicalTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir=HERE/'cache')
        self.addCleanup(temporary.cleanup)
        self.run=Path(temporary.name)
        self.root=self.run/'attempts/assembly_001/workspace/cases/toy'
        for name in [executor.REPAIRED,executor.SCALE,executor.CANDIDATES,
                'inputs/B_full.ply','outputs/stage_assembly/assembly.glb','outputs/stage_assembly/results.json']:
            p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'unchanged fixture')
        self.report=dict(executed=True,passed=False,base_hard_pass=True,current_and_exported_pass=True,
            targeted_controls={'tilted_pin':True},deterministic_and_frame_invariant=False,
            measurements={'tilted_pin':{'offset':metric(14.397032311313646,False)}},
            repeat_measurements={'tilted_pin':{'offset':metric(14.396998053747694,False)}},
            output_binding=executor.output_binding(self.root))
        save(self.root/technical.REPORT,self.report)
        self.attempt=dict(id='assembly_001',stage='assembly',operation='novel',status='rejected',artifact_hash='original',
            files={technical.REPORT:digest(self.root/technical.REPORT)},
            receipt={'checks':{'worker_completed':True,'validated_assembly':True},
                'authored_acceptance':{'report_sha256':digest(self.root/technical.REPORT)}})
        self.state=SimpleNamespace(directory=self.run,spec={'case_id':'toy'},
            data={'workflow':{},'pending':{'from_stage':'assembly'},'current':{'solid':'solid_001','assembly':'assembly_001'},
                'attempts':[self.attempt]},latest=lambda stage:self.attempt if stage=='assembly' else None,
            next_stage=lambda:'assembly',role=lambda:'global',commit=lambda:None)
        self.definition={'fixture':'unchanged'};self.program='unchanged measurement program'

    def grant(self):
        with patch('authored_acceptance_contract_v1.method',return_value=({},self.definition,self.program)):
            result=technical.prepare_resume(self.state,'global',{'failure_kind':'technical'})
        self.state.data['workflow'][technical.KEY]=result
        return result

    def test_exact_recorded_technical_failure_enables_read_only_reinspection(self):
        option=technical.reinspection_option(self.state,'assembly')
        self.assertTrue(option['available'])
        self.assertFalse(option['geometry_changed'])
        self.assertEqual(option['source_attempt'],'assembly_001')

    def test_fake_technical_label_cannot_grant_a_geometry_retry(self):
        with self.assertRaises(PermissionError):
            technical.prepare_resume(self.state,'global',{'failure_kind':'local_geometry'})
        self.attempt['status']='accepted'
        with self.assertRaises(ValueError):
            technical.prepare_resume(self.state,'global',{'failure_kind':'technical'})

    def test_two_geometric_failures_do_not_block_verified_technical_resume(self):
        store={};issue={'consecutive_no_improvement':2,'evidence_seen':[],'assessments':[],'extra_issued':False}
        args={'diagnosis_only':True,'recovery_assessment':{'failure_kind':'technical'}}
        with patch.object(bounded,'initialize',return_value=store),patch.object(bounded,'reconcile_review'),\
                patch.object(bounded,'terminal',return_value=False),patch.object(bounded,'active_issue',return_value=issue),\
                patch.object(bounded,'validate_assessment',side_effect=lambda s,r,a:a),\
                patch('authored_acceptance_contract_v1.method',return_value=({},self.definition,self.program)):
            bounded.before_action(self.state,'global','resume_specialist',args)
        self.assertIn('pending_technical',store)
        self.assertNotIn('pending_extra',store)
        self.assertEqual(issue['consecutive_no_improvement'],2)

    def test_diagnosis_is_allowed_but_new_pose_mesh_and_threshold_changes_are_blocked(self):
        self.grant()
        technical.guard(self.state,'assembly','diagnose',{'code':'read-only diagnostic'})
        for action,args in [('execute_stage',{'stage':'assembly','operation':'novel'}),
                ('execute_known',{}),('propose_region',{}),('approve_handoff',{})]:
            with self.subTest(action=action),self.assertRaises(PermissionError):
                technical.guard(self.state,'assembly',action,args)

    def test_identical_acceptance_rebinding_is_allowed_but_modified_method_is_not(self):
        self.grant()
        args={'stage':'assembly','operation':'register_acceptance','parameters':{'definition':self.definition},'code':self.program}
        technical.guard(self.state,'assembly','execute_stage',args)
        args['parameters']={'definition':{'fixture':'weaker'}}
        with self.assertRaises(PermissionError):technical.guard(self.state,'assembly','execute_stage',args)

    def test_stale_grant_rejected(self):
        self.grant();self.state.data['current']['solid']='different'
        with self.assertRaises(ValueError):technical.guard(self.state,'assembly','diagnose',{})

    def test_old_failed_receipt_cannot_be_accepted_directly(self):
        self.grant()
        with self.assertRaises(PermissionError):technical.guard(self.state,'assembly','review_stage',{'stage':'assembly'})
        self.assertNotIn('review_stage',technical.filter_actions(self.state,'assembly',['review_stage','diagnose']))

    def test_reinspection_updates_grant_then_success_returns_normal_handoff(self):
        self.grant();self.attempt.update(id='assembly_002',operation='reinspect',status='awaiting_review')
        self.state.data['current']['assembly']='assembly_002'
        technical.after_action(self.state,'assembly','reinspect_stage',{'status':'awaiting_review'})
        technical.guard(self.state,'assembly','review_stage',{'stage':'assembly'})
        technical.after_action(self.state,'assembly','review_stage',{'status':'accepted'})
        self.assertNotIn(technical.KEY,self.state.data['workflow'])

    def test_corrupt_report_or_changed_outputs_cannot_be_reinspected_as_unchanged(self):
        (self.root/'outputs/stage_assembly/assembly.glb').write_bytes(b'changed pose')
        self.assertFalse(technical.reinspection_option(self.state,'assembly')['available'])
        (self.root/technical.REPORT).write_text('{}')
        self.assertFalse(technical.option(self.state)['available'])

    def test_frozen_base_checks_reused_only_for_byte_identical_candidate(self):
        target=self.run/'attempts/assembly_002/workspace/cases/toy'
        shutil.copytree(self.root,target)
        attempt={'id':'assembly_002','stage':'assembly','operation':'reinspect','inspection_source_attempt':'assembly_001'}
        self.assertEqual(technical.reuse_base_validation(self.state,attempt,target),'assembly_001')
        (target/'outputs/stage_assembly/results.json').write_bytes(b'changed placement')
        with self.assertRaises(ValueError):technical.reuse_base_validation(self.state,attempt,target)

    def test_technical_measurement_failure_is_not_geometric_no_improvement(self):
        self.assertTrue(bounded.technical_attempt({'receipt':{'authored_acceptance':{'technical_failure_kind':'measurement_repeatability'}}}))
        self.assertFalse(bounded.technical_attempt({'receipt':{'checks':{'validated_assembly':False}}}))


if __name__=='__main__':unittest.main()
