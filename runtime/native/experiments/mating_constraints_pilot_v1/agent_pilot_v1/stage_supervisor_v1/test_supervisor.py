import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from backend import Backend
from contracts import default_contract
from controller import Controller
from engine import Supervisor
from memory import Memory
from paths import CPU, PROJECT, ROOT, digest, manifest, object_hash, read, save


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(dir=ROOT,prefix='test_')
        self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        self.memory=Memory(self.directory/'memory')
        self.memory.initialize()
        self.contract=default_contract('A through-hole, retain body')
        self.contract['max_total_attempts']=40
        self.contract['max_no_progress_reworks']=99
        for stage in self.contract['stages']:
            stage['max_attempts']=6
        self.engine=Supervisor.create(self.directory/'session',self.contract,self.memory)

    def produce(self,stage,hard=True,operation='default',issue=None,method=None,parameters=None,evidence=None):
        if issue:
            self.plan(issue,operation,parameters or {},method)
        attempt=self.engine.begin(stage,operation,parameters or {},issue,method)
        path=self.engine.directory/attempt['id']
        save(path/'artifact.json',dict(stage=stage,version=len(self.engine.state['attempts'])))
        files=manifest(path)
        self.engine.produced(attempt['id'],files,dict(hard_pass=hard,artifact_hash=object_hash(files),
            checks={'independent':hard},evidence=evidence or {},media=[]))
        return attempt

    def plan(self,issue,operation,parameters,method=None):
        stage=next(row['stage'] for row in self.engine.state['issues'] if row['id']==issue)
        rubric=next(iter(next(row['rubrics'] for row in self.contract['stages'] if row['id']==stage)))
        return self.engine.plan_rework(issue,operation,method,parameters,
            'Specific synthetic failure diagnosed',['checks.independent'],'Apply the specified targeted synthetic correction',rubric)

    def review(self,stage,passed=True,tags=None):
        inspection=self.engine.inspect(stage)
        return self.engine.review(stage,inspection['inspection_token'],
            {key:passed for key in inspection['rubrics']},tags or [],'Reviewed current evidence')

    def advance_to(self,stage):
        for parent in self.engine.upstream(stage):
            self.produce(parent)
            self.review(parent)

    def failure(self,stage='solid',tags=None,evidence=None):
        self.advance_to(stage)
        self.produce(stage,evidence=evidence)
        return self.review(stage,False,tags or ['duplicate_shell'])['issue']

    def test_execution_does_not_accept(self):
        self.produce('mm')
        with self.assertRaisesRegex(ValueError,'Upstream'):
            self.engine.begin('trellis','default',{})

    def test_mm_rejection_blocks_trellis(self):
        self.failure('mm',['blind_recess'])
        with self.assertRaisesRegex(ValueError,'Upstream'):
            self.engine.begin('trellis','default',{})

    def test_numeric_failure_cannot_be_overridden(self):
        self.produce('mm',hard=False)
        self.assertFalse(self.review('mm')['passed'])

    def test_complete_rubrics_required(self):
        self.produce('mm')
        token=self.engine.inspect('mm')['inspection_token']
        with self.assertRaises(ValueError):
            self.engine.review('mm',token,{},[],'looks fine')

    def test_stale_token_rejected(self):
        self.produce('mm')
        with self.assertRaises(ValueError):
            self.engine.review('mm','stale',{},[],'looks fine')

    def test_changed_artifact_rejected(self):
        attempt=self.produce('mm')
        self.engine.inspect('mm')
        (self.engine.directory/attempt['id']/'artifact.json').write_text('changed')
        with self.assertRaises(ValueError):
            self.review('mm')

    def test_restart_verifies_artifacts(self):
        attempt=self.produce('mm')
        self.review('mm')
        (self.engine.directory/attempt['id']/'artifact.json').write_text('changed')
        with self.assertRaises(ValueError):
            Supervisor(self.engine.directory,self.memory)

    def test_retrieve_required_before_rework(self):
        issue=self.failure('mm',['blind_recess'])
        with self.assertRaisesRegex(ValueError,'Retrieve'):
            self.engine.begin('mm','default',{'prompt':'through-hole'},issue['id'])

    def test_known_shell_blocks_invention(self):
        issue=self.failure()
        matches=self.engine.retrieve(issue['id'])
        self.assertEqual(matches['methods'][0]['id'],'shell_selection_v1')
        with self.assertRaisesRegex(ValueError,'Existing remedies'):
            self.engine.begin('solid','novel',{},issue['id'])

    def test_model_cannot_dismiss_known_method(self):
        issue=self.failure()
        self.engine.retrieve(issue['id'])
        with self.assertRaises(ValueError):
            self.engine.method_outcome(issue['id'],'shell_selection_v1','not_applicable',{'reason':'I think so'})

    def test_preflight_excludes_three_components_not_two(self):
        issue=self.failure(evidence={'components':3})
        self.engine.retrieve(issue['id'])
        backend=Backend(self.engine)
        result=backend.preflight('solid',issue['id'],'shell_selection_v1',{})
        self.assertEqual(result['status'],'not_applicable')
        self.engine.authorize_resolution('solid',issue['id'],'novel')

    def test_missing_evidence_cannot_dismiss_method(self):
        issue=self.failure(evidence={'components':2})
        self.engine.retrieve(issue['id'])
        result=Backend(self.engine).preflight('solid',issue['id'],'shell_selection_v1',{})
        self.assertEqual(result['status'],'needs_evidence')
        with self.assertRaises(ValueError):
            self.engine.authorize_resolution('solid',issue['id'],'novel')

    def test_new_word_cannot_bypass_stage_memory(self):
        issue=self.failure(tags=['brand_new_word'])
        self.engine.retrieve(issue['id'])
        with self.assertRaisesRegex(ValueError,'Existing remedies'):
            self.engine.authorize_resolution('solid',issue['id'],'novel')

    def test_failed_old_method_is_remembered(self):
        issue=self.failure()
        self.engine.retrieve(issue['id'])
        self.produce('solid',operation='known',issue=issue['id'],method='shell_selection_v1')
        new_issue=self.review('solid',False,['duplicate_shell'])['issue']
        self.engine.retrieve(new_issue['id'])
        self.engine.authorize_resolution('solid',new_issue['id'],'novel')
        matches=self.memory.lookup('solid',['duplicate_shell'])
        self.assertTrue(matches[0]['recent_outcomes'])

    def test_old_tools_are_retained(self):
        for stage,tag,expected in [('repair','export_precision','precision_export_v1'),
                ('solid','zero_area_face','collinear_face_v1'),('candidates','ray_miss','exact_ray_recheck_v1'),
                ('repair','large_bore','scaled_bore_precision_v1')]:
            self.assertIn(expected,[row['id'] for row in self.memory.lookup(stage,[tag]) if row['relevant']])

    def test_failed_methods_do_not_cycle_after_second_failure(self):
        issue=self.failure(tags=['duplicate_shell','collinear_face'])
        for method in ('shell_selection_v1','collinear_face_v1'):
            self.engine.retrieve(issue['id'])
            self.produce('solid',operation='known',issue=issue['id'],method=method)
            issue=self.review('solid',False,['duplicate_shell','collinear_face'])['issue']
        self.engine.retrieve(issue['id'])
        self.engine.authorize_resolution('solid',issue['id'],'novel')

    def test_unreviewed_script_not_reusable(self):
        entry=self.memory.remember(dict(stages=['mm'],tags=['blind_recess'],conditions='test',description='test'),
            'print(1)',{'synthetic':True})
        with self.assertRaises(ValueError):
            self.memory.require(entry['id'])

    def test_promotion_requires_complete_independent_reviews(self):
        entry=self.memory.remember(dict(stages=['mm'],tags=['blind_recess'],conditions='test',description='test'),
            'print(1)',{'synthetic':True})
        attempt=self.produce('mm')
        attempt['learned_method_id']=entry['id']
        self.engine.commit()
        self.review('mm')
        with self.assertRaises(ValueError):
            self.memory.promote_completed(self.engine.directory)
        for stage in self.engine.state['stages'][1:]:
            self.produce(stage)
            self.review(stage)
        promoted=self.memory.require(entry['id'])
        self.assertEqual(promoted['maturity'],'validated_on_completed_case')
        self.assertFalse(promoted['automatic_reuse'])

    def test_rollback_invalidates_descendants_preserves_budget(self):
        self.failure('solid',['global_distortion'])
        used=len(self.engine.state['attempts'])
        issue=self.engine.rollback('solid','mm','MM body was wrong',['global_distortion'])
        self.assertEqual(used,len(self.engine.state['attempts']))
        self.assertTrue(all(row['status']=='invalidated' for row in self.engine.state['attempts']))
        self.engine.retrieve(issue['id'])
        self.plan(issue['id'],'default',{'seed':43})
        self.engine.begin('mm','default',{'seed':43},issue['id'])
        with self.assertRaises(ValueError):
            self.engine.begin('trellis','default',{})

    def test_identical_retry_blocked(self):
        issue=self.failure('mm',['blind_recess'])
        self.engine.retrieve(issue['id'])
        with self.assertRaisesRegex(ValueError,'Identical'):
            self.engine.begin('mm','default',{},issue['id'])

    def test_attempt_budget_survives_restart(self):
        for index in range(6):
            issue=None if index==0 else self.engine.state['issues'][-1]['id']
            if issue:
                self.engine.retrieve(issue)
            self.produce('mm',parameters={'prompt':'targeted correction %d'%index},issue=issue)
            self.review('mm',False,['blind_recess'])
            self.engine=Supervisor(self.engine.directory,self.memory)
        issue=self.engine.state['issues'][-1]['id']
        self.engine.retrieve(issue)
        with self.assertRaisesRegex(ValueError,'budget'):
            self.engine.begin('mm','default',{'prompt':'targeted correction final'},issue)

    def test_seed_only_rework_rejected(self):
        issue=self.failure('mm',['blind_recess'])
        self.engine.retrieve(issue['id'])
        with self.assertRaisesRegex(ValueError,'seed-only'):
            self.plan(issue['id'],'default',{'seed':43})

    def test_rework_without_plan_rejected(self):
        issue=self.failure('mm',['blind_recess'])
        self.engine.retrieve(issue['id'])
        with self.assertRaisesRegex(ValueError,'rework plan'):
            self.engine.begin('mm','default',{'prompt':'Describe open back rather than blind cavity'},issue['id'])

    def test_nonexistent_evidence_cannot_justify_rework(self):
        issue=self.failure('mm',['blind_recess'])
        self.engine.retrieve(issue['id'])
        with self.assertRaisesRegex(ValueError,'absent'):
            self.engine.plan_rework(issue['id'],'default',None,{'prompt':'different'},
                'Specific cause identified here',['evidence.made_up'],'Apply a targeted correction here','target_intent')

    def test_failed_targeted_improvement_pauses_without_more_work(self):
        self.engine.contract['max_no_progress_reworks']=1
        issue=self.failure('mm',['blind_recess'])
        self.engine.retrieve(issue['id'])
        self.produce('mm',issue=issue['id'],parameters={'prompt':'targeted aperture correction'})
        self.review('mm',False,['blind_recess'])
        self.assertEqual(self.engine.state['status'],'paused_no_progress')
        with self.assertRaisesRegex(ValueError,'paused'):
            self.engine.begin('mm','default',{'prompt':'try a third time'})

    def test_wall_budget_survives_restart(self):
        import time
        self.engine.state['started_at']=time.time()-self.contract['max_wall_seconds']-1
        self.engine.commit()
        self.engine=Supervisor(self.engine.directory,self.memory)
        with self.assertRaisesRegex(ValueError,'time budget'):
            self.engine.begin('mm','default',{})
        self.assertEqual(self.engine.state['status'],'paused_time_budget')

    def test_uncertain_worker_not_replayed(self):
        self.engine.begin('mm','default',{})
        with self.assertRaises(ValueError):
            self.engine.begin('mm','default',{'seed':43})

    def test_other_attachment_not_bore(self):
        self.engine.contract['attachment_type']='planar_snap'
        with self.assertRaisesRegex(ValueError,'attachment type'):
            Backend(self.engine).validate_options('repair','default',{})

    def test_tool_errors_present_in_next_snapshot(self):
        save(self.engine.directory/'agent_run/journal.json',dict(tools=[dict(name='execute_stage',
            status='completed',result={'error':'upstream rejected'})]))
        snapshot=Controller(self.engine,None).snapshot()
        self.assertIn('upstream rejected',snapshot[1]['content'][0]['text'])

    def test_tool_json_requires_object(self):
        with self.assertRaises(ValueError):
            Controller(self.engine,None).execute('execute_stage',dict(stage='mm',parameters_json='[]',issue_id=''))

    def test_worker_blocks_gt_and_b(self):
        workspace=self.directory/'isolated'
        workspace.mkdir()
        for forbidden in ('B_fit.json',str(PROJECT.parents[1] / 'data' / 'j1.0.0/joint/no_file')):
            script="from pathlib import Path; from worker import setup; setup(Path(%r),False); open(%r)"%(str(workspace),forbidden)
            result=subprocess.run([CPU,'-B','-c',script],cwd=ROOT,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('PermissionError',result.stderr)

    def test_known_code_hash_checked(self):
        with patch('memory.digest',return_value='changed'):
            with self.assertRaisesRegex(ValueError,'changed'):
                self.memory.require('shell_selection_v1')


if __name__=='__main__':
    unittest.main()
