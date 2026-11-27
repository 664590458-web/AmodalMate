import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from checks import MESH_PATHS, inspect_stage
from paths import AGENT, CPU, LIBRARY, PROJECT, ROOT, digest, environment, load, manifest, object_hash, read, save, verify

PYTHON_SETTINGS = {'mm': 'AMODAL_MATE_MM_PYTHON', 'trellis': 'AMODAL_MATE_TRELLIS_PYTHON',
                   'cleanup': 'AMODAL_MATE_TRELLIS_PYTHON'}
OUTPUTS={'mm':['mm'],'trellis':['G4'],'cleanup':['official_geometry_standard'],
         'scale':['scale_then_axis_v1'],'solid':['solid_repair_final','solid_repair_v2','solid_repair'],
         'candidates':['agent_frozen','agent_existing','local_interface','agent_missing'],
         'repair':['stage_repair'],'assembly':['stage_assembly']}


def run_process(command,root,log,timeout,gpu=None):
    with log.open('x') as stream:
        process=subprocess.Popen(command,env=environment(root,gpu),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()
            return 'timeout'


class Backend:
    def __init__(self,supervisor,gpu=None,execute_generators=False):
        self.engine=supervisor
        self.session=supervisor.directory
        self.gpu=gpu
        self.execute_generators=execute_generators

    def root(self,attempt):
        return self.session/attempt['id']/'workspace/cases'/read(self.session/'inputs.json')['case_id']

    def prepare(self,attempt,previous=None):
        root=self.root(attempt)
        root.mkdir(parents=True,exist_ok=False)
        shutil.copytree(self.session/'input_A',root/'inputs')
        (root/'outputs').mkdir()
        (root/'cache').mkdir()
        (root/'reports').mkdir()
        (root/'logs').mkdir()
        (root/'models').mkdir()
        if previous:
            source=self.root(previous)/'outputs'
        elif attempt['dependencies']:
            parent=list(attempt['dependencies'].values())[-1]
            source=self.root(next(row for row in self.engine.state['attempts'] if row['id']==parent))/'outputs'
        else:
            source=None
        if source:
            shutil.copytree(source,root/'outputs',dirs_exist_ok=True)
        if attempt['operation']=='default':
            for name in OUTPUTS[attempt['stage']]:
                target=root/'outputs'/name
                if target.exists():
                    shutil.rmtree(target)
        if attempt['stage'] in ('repair','assembly'):
            for path in (self.session/'input_B').iterdir():
                shutil.copyfile(path,root/'inputs'/path.name)
        (root/'vendor').symlink_to(PROJECT/'vendor',target_is_directory=True)
        (root.parent/'repair_vendor').symlink_to(PROJECT/'experiments/interface_batch_v2/repair_vendor',target_is_directory=True)
        save(root/'reports/status.json',dict(gpu_work_authorized=self.execute_generators))
        save(root.parent/'protocol.json',dict(cases={root.name:{'walls':1}},prompts={root.name:(root/'inputs/prompt.txt').read_text().strip()}))
        return root

    def validate_options(self,stage,operation,parameters):
        if stage not in self.engine.state['stages'] or not isinstance(parameters,dict):
            raise ValueError('Registered stage and object parameters required')
        if stage in ('candidates','repair','assembly') and self.engine.contract['attachment_type']!='round_bore_shaft':
            raise ValueError('This attachment type needs its own trusted geometry adapter; never substitute bore constraints')
        allowed={'mm':{'seed','steps','prompt'},'trellis':{'seed','sparse_steps','shape_steps','sparse_guidance','shape_guidance'}}.get(stage,set())
        if operation=='known':
            allowed={'reference'}
        if set(parameters)-allowed:
            raise ValueError('Unsupported parameter; no silently ignored knobs')
        if 'seed' in parameters and (type(parameters['seed']) is not int or not 0<=parameters['seed']<2**31):
            raise ValueError('Invalid seed')
        if 'steps' in parameters and (type(parameters['steps']) is not int or not 1<=parameters['steps']<=50):
            raise ValueError('MM steps outside resource cap')
        for key in ('sparse_steps','shape_steps'):
            if key in parameters and (type(parameters[key]) is not int or not 1<=parameters[key]<=24):
                raise ValueError('TRELLIS sampling steps outside resource cap')
        for key in ('sparse_guidance','shape_guidance'):
            if key in parameters and (type(parameters[key]) not in (float,int) or not 0<=parameters[key]<=15):
                raise ValueError('TRELLIS guidance outside supported range')
        for key in ('prompt','negative_prompt'):
            if key in parameters and (not isinstance(parameters[key],str) or len(parameters[key])>2000):
                raise ValueError('Invalid prompt')
        if operation=='default' and stage in PYTHON_SETTINGS and (not self.execute_generators or self.gpu is None):
            raise ValueError('GPU execution disabled; use explicit --execute-generators --gpu without changing old experiment')

    def preflight(self,stage,issue_id,method_id,parameters):
        self.engine.authorize_resolution(stage,issue_id,'known',method_id)
        entry=self.engine.memory.require(method_id)
        if entry['operation']=='learned_script' and entry['attachment_type']!=self.engine.contract['attachment_type']:
            receipt=dict(verified_by_executor=True,reason='Validated attachment type differs from current task')
            self.engine.method_outcome(issue_id,method_id,'not_applicable',receipt)
            return dict(status='not_applicable',receipt=receipt)
        evidence=self.engine.latest(stage)['receipt'].get('evidence',{})
        reason=None
        if entry['operation']=='shell' and evidence.get('components') is not None and evidence['components']!=2:
            reason='Trusted component count is not two; old004 selector does not apply.'
        if entry['operation']=='collinear' and evidence.get('zero_area_faces')==0:
            reason='Trusted zero-area face count is zero.'
        if reason:
            receipt=dict(verified_by_executor=True,reason=reason,evidence_hash=object_hash(evidence))
            self.engine.method_outcome(issue_id,method_id,'not_applicable',receipt)
            return dict(status='not_applicable',receipt=receipt)
        if entry['operation']=='collinear' and stage=='repair':
            return dict(status='requires_upstream_rollback',target='solid',reason='Apply the existing collinear-face method to solid geometry upstream, not to an accepted ancestor inside repair')
        if entry['operation'] in ('shell','exact_rays') and 'reference' not in parameters:
            return dict(status='needs_evidence',reason='Supply A-derived axis/origin or explicit ray set; missing arguments do not make an old method inapplicable.')
        return None

    def execute(self,stage,parameters,issue_id=None,method_id=None):
        self.engine.ensure_active()
        operation='known' if method_id else 'default'
        self.validate_options(stage,operation,parameters)
        if method_id:
            result=self.preflight(stage,issue_id,method_id,parameters)
            if result:
                return result
            entry=self.engine.memory.require(method_id)
            if entry['operation']=='exact_rays':
                return self.known_diagnostic(issue_id,entry,parameters)
            if entry['operation']=='learned_script':
                if parameters:
                    raise ValueError('Learned script has no parameter adapter')
                return self.novel(stage,issue_id,Path(entry['code_path']).read_text(),entry['description'],entry['conditions'],method_id)
        previous=self.engine.latest(stage) if method_id else None
        attempt=self.engine.begin(stage,operation,parameters,issue_id,method_id)
        root=self.prepare(attempt,previous)
        if method_id and stage in ('repair','candidates'):
            for name in OUTPUTS[stage]:
                path=root/'outputs'/name
                if path.exists():
                    shutil.rmtree(path)
        protected=self.protected(root,stage)
        job=self.session/attempt['id']/'job.json'
        save(job,dict(root=str(root),stage=stage,operation=operation,parameters=parameters,
                      method=self.engine.memory.require(method_id) if method_id else None))
        interpreter=CPU if method_id or stage not in PYTHON_SETTINGS else os.environ[PYTHON_SETTINGS[stage]]
        code=run_process([interpreter,'-B',str(ROOT/'worker.py'),'--job',str(job)],root,
                         self.session/attempt['id']/'worker.log',min(1800,self.engine.remaining_seconds()),self.gpu)
        verify(root,protected)
        self.engine.dependencies(stage)
        return self.finish(attempt,code==0)

    def protected(self,root,stage):
        permitted=set(OUTPUTS[stage])
        permitted.add('supervisor_'+stage+'_post_edit.json')
        if stage in ('mm','trellis'):
            permitted.add('roi_tracking_v1')
        return {name:checksum for name,checksum in manifest(root).items()
                if name.startswith('inputs/') or (name.startswith('outputs/') and name.split('/')[1] not in permitted)}

    def diagnose(self,issue_id,code):
        if not isinstance(code,str) or not 1<=len(code.encode())<=24000:
            raise ValueError('Diagnostic code budget exceeded')
        directory,root,event=self.diagnostic_workspace(issue_id,code)
        (directory/'program.py').write_text(code)
        save(directory/'job.json',dict(root=str(root),directory=str(directory),diagnostic_only=True))
        protected=manifest(root)
        result=run_process([CPU,'-B',str(ROOT/'novel_worker.py'),'--job',str(directory/'job.json')],root,directory/'worker.log',min(450,self.engine.remaining_seconds()))
        verify(root,protected)
        event.update(status='completed' if result==0 else 'failed',returncode=result)
        self.engine.commit()
        return read(directory/'diagnosis.json') if result==0 else dict(status='diagnostic_failed',stage_acceptance=False)

    def diagnostic_workspace(self,issue_id,identity):
        self.engine.ensure_active()
        issue=next((row for row in self.engine.state['issues'] if row['id']==issue_id),None)
        if issue is None or self.engine.state['current'][issue['stage']]!=issue['attempt']:
            raise ValueError('Current issue required for diagnosis')
        if not any(row['issue_id']==issue_id for row in self.engine.state['retrievals']):
            raise ValueError('Retrieve existing experience before diagnosis')
        previous=[row for row in self.engine.state['events'] if row.get('kind')=='diagnostic']
        if self.engine.contract['max_diagnostics'] is not None and len(previous)>=self.engine.contract['max_diagnostics']:
            raise ValueError('Persistent diagnostic budget exhausted')
        signature=object_hash([issue['scope'],identity])
        if any(row['signature']==signature for row in previous):
            raise ValueError('Identical diagnostic already tried')
        directory=self.session/'diagnostics'/('%03d'%len(previous))
        event=dict(kind='diagnostic',issue_id=issue_id,signature=signature,status='started',directory=str(directory))
        self.engine.state['events'].append(event)
        self.engine.commit()
        source=self.root(self.engine.latest(issue['stage']))
        root=directory/'input'
        shutil.copytree(self.session/'input_A',root/'inputs')
        for stage in OUTPUTS:
            if stage in ('repair','assembly'):
                continue
            for name in OUTPUTS[stage]:
                if (source/'outputs'/name).exists():
                    shutil.copytree(source/'outputs'/name,root/'outputs'/name)
        return directory,root,event

    def known_diagnostic(self,issue_id,entry,parameters):
        directory,root,event=self.diagnostic_workspace(issue_id,[entry['id'],parameters])
        (root/'vendor').symlink_to(PROJECT/'vendor',target_is_directory=True)
        save(directory/'job.json',dict(root=str(root),stage='solid',operation='known',parameters=parameters,method=entry))
        protected=manifest(root)
        result=run_process([CPU,'-B',str(ROOT/'worker.py'),'--job',str(directory/'job.json')],root,directory/'worker.log',min(450,self.engine.remaining_seconds()))
        verify(root,protected)
        event.update(status='completed' if result==0 else 'failed',returncode=result)
        self.engine.commit()
        if result!=0:
            return dict(status='trusted_diagnostic_failed',stage_acceptance=False)
        receipt=dict(verified_by_executor=True,evidence=read(root/'worker_result.json')['result'],
            input_hashes=protected,method_code_sha256=entry['code_sha256'],diagnostic_only=True)
        self.engine.method_outcome(issue_id,entry['id'],'diagnostic_completed',receipt)
        return dict(status='trusted_diagnostic_completed',receipt=receipt,stage_acceptance=False,repair_performed=False)

    def finish(self,attempt,process_ok):
        root=self.root(attempt)
        attempt_dir=self.session/attempt['id']
        inspection=attempt_dir/'inspection'
        job=attempt_dir/'inspection_job.json'
        save(job,dict(root=str(root),stage=attempt['stage'],destination=str(inspection),process_ok=process_ok))
        code=run_process([CPU,'-B',str(ROOT/'inspect_worker.py'),'--job',str(job)],root,
                         attempt_dir/'inspection.log',min(600,self.engine.remaining_seconds()))
        if code==0:
            receipt=read(inspection/'inspection.json')
        else:
            receipt=dict(hard_pass=False,checks={'independent_checker_completed':False},media=[],evidence={'inspection_returncode':code})
        files=manifest(attempt_dir)
        receipt['artifact_hash']=object_hash(files)
        self.engine.produced(attempt['id'],files,receipt)
        return dict(attempt=attempt['id'],status='awaiting_review',hard_pass=receipt['hard_pass'],
                    next_action='inspect_stage, then explicitly review; execution never advances automatically')

    def novel(self,stage,issue_id,code,description,conditions,method_id=None):
        self.engine.authorize_resolution(stage,issue_id,'known' if method_id else 'novel',method_id)
        if not isinstance(code,str) or not 1<=len(code.encode())<=24000:
            raise ValueError('Code budget exceeded')
        if stage not in ('mm','trellis','cleanup','solid'):
            raise ValueError('This stage requires a task-specific trusted adapter; use diagnostics/rollback, not self-certified edits')
        previous=self.engine.latest(stage)
        parameters={} if method_id else dict(code_sha256=object_hash(code),description=description)
        attempt=self.engine.begin(stage,'known' if method_id else 'novel',parameters,issue_id,method_id)
        root=self.prepare(attempt,previous)
        protected=self.protected(root,stage)
        directory=self.session/attempt['id']
        (directory/'program.py').write_text(code)
        job=directory/'novel_job.json'
        save(job,dict(root=str(root),directory=str(directory),stage=stage))
        exitcode=run_process([CPU,'-B',str(ROOT/'novel_worker.py'),'--job',str(job)],root,directory/'novel.log',min(450,self.engine.remaining_seconds()))
        verify(root,protected)
        self.engine.dependencies(stage)
        result=self.finish(attempt,exitcode==0)
        if method_id:
            return dict(result,reused_method=method_id)
        entry=self.engine.memory.remember(dict(stages=[stage],tags=next(row['tags'] for row in self.engine.state['issues'] if row['id']==issue_id),
            description=description,conditions=conditions),code,dict(attempt=attempt['id'],session=str(self.session),result=result))
        attempt['learned_method_id']=entry['id']
        self.engine.commit()
        return dict(result,stored_method=entry['id'],maturity='provisional_until_independent_validation')
