import argparse
import base64
import fcntl
import json
from pathlib import Path
import shutil

from backend import Backend
from contracts import default_contract
from engine import Supervisor
from memory import Memory
from paths import AGENT, LIBRARY, OLD, PILOT, PROJECT, ROOT, digest, identifier, manifest, object_hash, read, save, verify
from policy import action_identity, enabled, evidence_scope, stalled_actions


def schema(name,description,properties):
    return dict(type='function',name=name,description=description,strict=True,
        parameters=dict(type='object',properties=properties,required=list(properties),additionalProperties=False))


TEXT={'type':'string'}
TOOLS=[
    schema('pause_task','Stop without further API/GPU calls when evidence or a credible remedy is missing. Preserve all versions and explain what is needed; do not label a pause success.',dict(reason=TEXT)),
    schema('execute_stage','Execute a stage only when every upstream version is explicitly accepted. On rework use the current issue_id and retrieve memory first. parameters_json contains supported generator parameters; empty string issue_id for first execution.',dict(stage=TEXT,parameters_json=TEXT,issue_id=TEXT)),
    schema('review_stage','Judge every frozen rubric using the supplied CURRENT images/numeric inspection. verdicts_json maps exact rubric ids to booleans. Uncertainty must not pass. Failing numerical checks cannot be overridden. issues are canonical symptoms, not a success claim.',dict(stage=TEXT,inspection_token=TEXT,verdicts_json=TEXT,issues={'type':'array','items':TEXT},reason=TEXT)),
    schema('retrieve_methods','Mandatory before reworking a failure: retrieve verified tools, diagnostic/negative history and applicability conditions. Known errors must not be rediscovered.',dict(issue_id=TEXT)),
    schema('plan_rework','After retrieval/diagnosis, explain the cause, cite current receipt paths such as evidence.components, specify a targeted change and an existing FAILED rubric/check to improve. operation is default/known/novel. parameters_json binds the exact supported execution parameters ({} for novel/learned scripts); method_id is empty unless known. No seed-only blind rerolls.',dict(issue_id=TEXT,operation=TEXT,method_id=TEXT,parameters_json=TEXT,cause=TEXT,evidence_refs={'type':'array','items':TEXT},change=TEXT,expected_check=TEXT)),
    schema('diagnose_stage','After memory retrieval, inspect A-only images/mesh in a read-only numerical sandbox to obtain evidence needed by an existing method. Write /work/diagnosis.json. /input/inputs and /input/outputs contain A only. Findings cannot dismiss known methods or accept a stage; independent tools still validate them.',dict(issue_id=TEXT,code=TEXT)),
    schema('try_known_method','Execute a retrieved existing method; independent preflight determines applicability. Missing arguments require evidence, not inventing a replacement. parameters_json may supply A-only reference geometry.',dict(stage=TEXT,issue_id=TEXT,method_id=TEXT,parameters_json=TEXT)),
    schema('rollback','Return to an actual upstream stage when its defect caused the reviewed failure. Keeps every old output, invalidates all descendants, does NOT reset budgets. Tags describe the upstream cause.',dict(from_stage=TEXT,target=TEXT,reason=TEXT,tags={'type':'array','items':TEXT})),
    schema('explore_new_method','Only AFTER existing relevant methods were independently ruled out/tried. Execute new code in an A-only numerical sandbox for mm/trellis/cleanup/solid. Output A_completed.png for mm, otherwise repaired.npz in unchanged native coordinates. /input has input images and stage outputs. New code remains provisional, never self-certifies a repair.',dict(stage=TEXT,issue_id=TEXT,code=TEXT,description=TEXT,conditions=TEXT)),
]
INSTRUCTIONS='''You are the process reviewer and owner, not a terminal bore-repair selector. At EVERY stage inspect the current real artifact and numerical evidence before progressing. Execution success is not task success. If MM did not produce the requested interface, repair/retry MM before TRELLIS. If raw 3D is globally wrong, revisit 3D rather than trying to hide the defect by downstream cutting. Trace newly introduced cleanup damage to cleanup rather than blaming generation without before/after evidence.
Failure does NOT mean automatically rerun. Diagnose, retrieve experience, and make plan_rework with evidence, a causal hypothesis, a concrete changed action and a currently failing check to improve. Never resubmit only a different seed. Default budgets: at most one targeted rework per stage, 12 total attempts, 4 diagnoses, 2 rollbacks to distinct targets, 32 model requests, a 3600-second wall window including waits. Failed targeted improvement pauses the task; do not bypass this with another stage, new run, or relaxed rubric. If you cannot propose an evidence-based improvement, stop and explain what evidence/action is needed. A pause is not success.
Use one common review/rework/rollback loop across task types; do not force every assembly into a bore workflow. The current task declares its interface and frozen rubrics. Do not weaken them to accept a bad output. Agent visual judgement is a review, not proof of hidden topology. Uncertainty is failure/needs evidence, not pass. B exact geometry is unavailable before accepted A candidates, and GT is never available. Visible protection deferred is not passed.
MANDATORY MEMORY FIRST: retrieve_methods for each issue before any rework. Reuse verified applicable methods exactly, with their preconditions. Unknown applicability must be checked, not waved away. Independent executor—not your assertion—can rule out an old method. Known failed/diagnostic ideas are memories, not valid repair recipes. Try existing tools before writing replacements. If a new method is genuinely needed, explain what old methods did not cover, execute it, and re-review its output. Saved novel scripts are provisional until independent controls; never call them generally validated.
The context is a compact current snapshot; all versions and outcomes persist on disk. A passed stage can be rolled back if downstream evidence identifies an upstream cause; all dependent results become stale. Budgets survive rollback/restart. Never repeatedly submit the identical operation on identical inputs. Do not touch original projects or previous experiments. For round-bore tasks the supplied repair/search tools are available; other attachment types require an appropriate independent adapter, not pretending a hole check is universal. Finish only with the actual status, failures, and whether the complete task passed; if blocked, explain the precise missing capability or evidence. No insertion-path test. No GT-derived repair.'''


def initialize(case,name,contract=None):
    identifier(case);identifier(name)
    source=OLD/'cases'/case
    if case not in ('case_034','case_077','case_085'):
        raise ValueError('Only previously user-approved cases are imported by this CLI')
    intent=(source/'inputs/prompt.txt').read_text().strip()
    memory=Memory();memory.initialize()
    engine=Supervisor.create(ROOT/'runs'/name,contract or default_contract(intent),memory)
    input_a=engine.directory/'input_A';input_a.mkdir()
    input_b=engine.directory/'input_B';input_b.mkdir()
    names=('A_occluded.png','A_visible_white.png','A_visible_mask.png','occluder_mask.png','camera.json',
           'observation.json','trellis_crop_override.json','prompt.txt')
    for filename in names:
        shutil.copyfile(source/'inputs'/filename,input_a/filename)
    for filename in ('B_fit.json','B_full.ply'):
        shutil.copyfile(source/'inputs'/filename,input_b/filename)
    save(engine.directory/'inputs.json',dict(case_id=case,A=manifest(input_a),B=manifest(input_b),source_case=str(source),GT_copied=False))
    sources={str(path):digest(path) for path in ROOT.glob('*.py')}
    for directory in (LIBRARY,AGENT,PILOT/'scripts',PILOT/'missing_bore_v1/scripts',PILOT/'followup_repair_v2/scripts',
                      PROJECT/'experiments/short_prompt_full_v1/scripts',PROJECT/'experiments/locked_prompt_batch_v1/scripts'):
        sources.update({str(path):digest(path) for path in directory.glob('*.py')})
    for entry in memory.all():
        if entry.get('code_path'):
            sources[entry['code_path']]=entry['code_sha256']
    for path in (AGENT/'codex_transport.py',AGENT/'adaptive_repair_v1/sandbox.py',AGENT/'adaptive_repair_v1/sandbox_entry.py'):
        sources[str(path)]=digest(path)
    save(engine.directory/'release.json',dict(files=sources,memory_catalog_sha256=digest(memory.directory/'catalog.json')))
    return engine


class Controller:
    def __init__(self,engine,backend):
        self.engine,self.backend=engine,backend

    def snapshot(self):
        state=self.engine.state
        snapshot=dict(intent=self.engine.contract['intent'],attachment_type=self.engine.contract['attachment_type'],
            status=state['status'],stages={stage:({'id':row['id'],'status':row['status']} if (row:=self.engine.latest(stage)) else None) for stage in state['stages']},
            issues=state['issues'][-8:],recent_method_attempts=state['method_attempts'][-8:],rollbacks=state['rollbacks'][-3:],
            attempts_used=len(state['attempts']),max_total_attempts=self.engine.contract['max_total_attempts'])
        snapshot.update(rework_plans=state['rework_plans'][-3:],remaining_wall_seconds=None if self.engine.contract['max_wall_seconds'] is None else self.engine.remaining_seconds(),
            stop_reason=state.get('stop_reason'))
        instructions = INSTRUCTIONS
        if enabled(self.engine.contract):
            beginning = instructions.index('Default budgets:')
            ending = instructions.index('Use one common review/', beginning)
            instructions = instructions[:beginning] + (
                'RESOURCE POLICY: Tokens, request totals, wall time, stage/diagnostic/rollback counts are warnings, not automatic stop reasons. '
                'Continue useful evidence-based work after warnings. Do not hand off to the main session merely because a warning fired. '
                'Three consecutive targeted reworks without independently measured improvement pause the task; improvement is not final acceptance. '
                'Repeated identical tools on unchanged evidence reuse the saved result, never rerun. Three identical decisions or eight consecutive '
                'actions without artifact/review/diagnostic progress pause for a concrete missing-evidence report. '
                'Known methods first, no seed-only retry, no threshold relaxation or uncertain execution replay.\n'
            ) + instructions[ending:]
            snapshot['resource_policy'] = self.engine.contract['resource_policy']
            snapshot['resource_notices'] = state.get('resource_notices', {})
            usage_path = self.engine.directory/'agent_run/resource_usage.json'
            if usage_path.exists():
                snapshot['external_API_usage'] = read(usage_path)
        media=[]
        journal_path=self.engine.directory/'agent_run/journal.json'
        if journal_path.exists():
            snapshot['recent_tool_results']=[{key:row.get(key) for key in ('name','status','result')} for row in read(journal_path)['tools'][-4:]]
        for stage in state['stages']:
            current=self.engine.latest(stage)
            if current and current['status']=='awaiting_review':
                inspection=self.engine.inspect(stage)
                media=inspection['receipt']['media']
                snapshot['current_inspection']=inspection
                break
        if 'current_inspection' not in snapshot:
            for stage in state['stages']:
                current=self.engine.latest(stage)
                if current and current['status'] in ('rejected','invalidated'):
                    snapshot['current_failure']=dict(stage=stage,attempt=current['id'],receipt=current['receipt'])
                    media=current['receipt'].get('media',[])
                    break
        if state['retrievals']:
            snapshot['last_memory_retrieval']=state['retrievals'][-1]
        content=[dict(type='input_text',text=json.dumps(snapshot,ensure_ascii=False))]
        for filename in media[:8]:
            path=Path(filename)
            mime='image/jpeg' if path.suffix=='.jpg' else 'image/png'
            content.append(dict(type='input_image',image_url='data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode(),detail='high'))
        return [dict(role='system',content=instructions),dict(role='user',content=content)]

    def execute(self,name,arguments):
        tool=next((row for row in TOOLS if row['name']==name),None)
        if tool is None or not isinstance(arguments,dict) or set(arguments)!=set(tool['parameters']['required']):
            raise ValueError('Malformed tool arguments')
        for key,specification in tool['parameters']['properties'].items():
            value=arguments[key]
            if specification['type']=='string' and not isinstance(value,str):
                raise ValueError('String argument required: '+key)
            if specification['type']=='array' and (not isinstance(value,list) or len(value)>32 or any(not isinstance(item,str) for item in value)):
                raise ValueError('String list required: '+key)
        for key in ('parameters_json','verdicts_json'):
            if key in arguments and not isinstance(json.loads(arguments[key]),dict):
                raise ValueError('JSON object required: '+key)
        if name=='pause_task':
            if len(arguments['reason'].strip())<12:
                raise ValueError('Explain why no further useful work is authorized')
            self.engine.pause('paused_needs_evidence',arguments['reason'])
            return dict(status=self.engine.state['status'],reason=arguments['reason'])
        if name=='execute_stage':
            return self.backend.execute(arguments['stage'],json.loads(arguments['parameters_json']),arguments['issue_id'] or None)
        if name=='review_stage':
            return self.engine.review(arguments['stage'],arguments['inspection_token'],json.loads(arguments['verdicts_json']),arguments['issues'],arguments['reason'])
        if name=='retrieve_methods':
            return self.engine.retrieve(arguments['issue_id'])
        if name=='plan_rework':
            parameters=json.loads(arguments['parameters_json'])
            issue=next((row for row in self.engine.state['issues'] if row['id']==arguments['issue_id']),None)
            if issue is None:
                raise ValueError('Current issue required')
            if arguments['operation']!='novel':
                self.backend.validate_options(issue['stage'],arguments['operation'],parameters)
            return self.engine.plan_rework(**{key:value for key,value in arguments.items() if key!='parameters_json'},parameters=parameters)
        if name=='diagnose_stage':
            return self.backend.diagnose(**arguments)
        if name=='try_known_method':
            return self.backend.execute(arguments['stage'],json.loads(arguments['parameters_json']),arguments['issue_id'],arguments['method_id'])
        if name=='rollback':
            return self.engine.rollback(**arguments)
        if name=='explore_new_method':
            return self.backend.novel(**arguments)
        raise ValueError('Unregistered tool')

    def live(self,resume=False):
        from transport import Transport
        directory=self.engine.directory/'agent_run';directory.mkdir(exist_ok=True)
        journal_path=directory/'journal.json'
        journal=read(journal_path) if journal_path.exists() else dict(status='ready',tools=[],pending_response=None)
        if any(self.engine.latest(stage) and self.engine.latest(stage)['status']=='running' for stage in self.engine.state['stages']):
            raise ValueError('Uncertain worker state requires reconciliation; do not replay')
        if journal['status'] not in ('ready','complete') and not resume:
            raise ValueError('Explicit resume required; no automatic API/tool replay')
        if any(row['status']=='started' for row in journal['tools']):
            raise ValueError('Uncertain tool execution: verify its artifacts before any continuation')
        if any(row.get('status')=='started' for row in self.engine.state['events']):
            raise ValueError('Uncertain diagnostic execution requires reconciliation')
        if journal['status']=='complete':
            return journal
        options = {'soft_limits': self.engine.contract['resource_policy']['soft_limits']} if enabled(self.engine.contract) else {}
        transport=Transport(directory,self.engine.contract['max_model_requests'],self.engine.contract['max_known_tokens'], **options)
        while self.engine.state['status']=='active':
            try:
                self.engine.ensure_active()
                if journal['pending_response'] is not None:
                    response_path=directory/('response_%03d.json'%journal['pending_response'])
                    if not response_path.exists():
                        if not resume:
                            raise ValueError('Previous request has no completed response')
                        journal['pending_response']=None
                        save(journal_path,journal,replace=True)
                        resume=False
                        continue
                    body=read(response_path)
                else:
                    journal.update(status='requesting',pending_response=len(transport.calls)+1)
                    save(journal_path,journal,replace=True)
                    body=transport.request(self.snapshot(),TOOLS)
                calls=[row for row in body['output'] if row.get('type')=='function_call']
                if not calls:
                    self.engine.pause('paused_model_stopped','Model stopped before completing the task; no automatic reprompt or rework')
                    journal.update(status='model_stopped_before_task_complete',pending_response=None,
                        assessment_not_acceptance=body['output'])
                    save(journal_path,journal,replace=True)
                    return journal
                if len(calls)!=1 or calls[0]['name'] not in {row['name'] for row in TOOLS}:
                    raise ValueError('Expected one recognized completed tool')
                call=calls[0]
                previous=next((row for row in journal['tools'] if row['call_id']==call['call_id']),None)
                if previous:
                    if previous['status']!='completed':
                        raise ValueError('Do not replay uncertain tool')
                else:
                    arguments = json.loads(call['arguments'])
                    before_scope = evidence_scope(self.engine.state)
                    signature = action_identity(call['name'], arguments, self.engine.state)
                    cached = next((row for row in reversed(journal['tools']) if row.get('action_signature') == signature
                        and row['status'] == 'completed'), None) if enabled(self.engine.contract) else None
                    record=dict(call_id=call['call_id'],name=call['name'],arguments=arguments,status='started',action_signature=signature)
                    journal['tools'].append(record);save(journal_path,journal,replace=True)
                    try:
                        result = dict(cached['result'], cached_result=True) if cached else self.execute(record['name'],record['arguments'])
                    except ValueError as error:
                        if any(row['status']=='running' for row in self.engine.state['attempts']):
                            raise
                        result=dict(status='rejected_by_controller',reason=str(error))
                    record.update(status='completed',result=result)
                    if enabled(self.engine.contract):
                        record['meaningful_progress'] = evidence_scope(self.engine.state) != before_scope
                        policy = self.engine.contract['resource_policy']
                        repeats = sum(row.get('action_signature') == signature for row in journal['tools'])
                        if self.engine.state['status'] == 'active' and repeats >= policy['repeated_action_limit']:
                            self.engine.pause('paused_repeated_action', 'Repeated identical decision on unchanged evidence; saved tool result reused, no automatic main-session takeover')
                        elif self.engine.state['status'] == 'active' and stalled_actions(journal['tools']) >= policy['max_stalled_actions']:
                            self.engine.pause('paused_no_progress', 'No artifact/review/diagnostic progress across consecutive actions; explain missing evidence or a genuinely new plan')
                    else:
                        recent=journal['tools'][-2:]
                        if len(recent)==2 and all(row.get('result',{}).get('status')=='rejected_by_controller' for row in recent):
                            self.engine.pause('paused_controller_errors','Two consecutive rejected actions; stop paying for repeated invalid decisions')
                journal.update(status='ready',pending_response=None)
                save(journal_path,journal,replace=True)
            except Exception as error:
                journal.update(status='stopped',error_class=type(error).__name__)
                save(journal_path,journal,replace=True)
                raise
        journal['status']=self.engine.state['status'];save(journal_path,journal,replace=True)
        return journal


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=['init','status','run'])
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--case',default='case_085')
    parser.add_argument('--gpu')
    parser.add_argument('--execute-generators',action='store_true')
    parser.add_argument('--send',action='store_true')
    parser.add_argument('--resume',action='store_true')
    arguments=parser.parse_args();identifier(arguments.run_name)
    if arguments.operation=='init':
        engine=initialize(arguments.case,arguments.run_name)
        print(engine.directory);return
    engine=Supervisor(ROOT/'runs'/arguments.run_name,Memory())
    inputs=read(engine.directory/'inputs.json')
    verify(engine.directory/'input_A',inputs['A']);verify(engine.directory/'input_B',inputs['B'])
    release=read(engine.directory/'release.json')
    for filename,checksum in release['files'].items():
        if digest(filename)!=checksum:
            raise ValueError('Frozen implementation changed; initialize a new version')
    if digest(engine.memory.directory/'catalog.json')!=release['memory_catalog_sha256']:
        raise ValueError('Frozen known-method catalog changed')
    backend=Backend(engine,arguments.gpu,arguments.execute_generators)
    controller=Controller(engine,backend)
    if arguments.operation=='status' or not arguments.send:
        print(json.dumps(controller.snapshot()[1]['content'][0],ensure_ascii=False));return
    with (engine.directory/'runner.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=controller.live(arguments.resume)
        print(json.dumps(dict(status=result['status'],journal=str(engine.directory/'agent_run/journal.json')),ensure_ascii=False))


if __name__=='__main__':
    main()
