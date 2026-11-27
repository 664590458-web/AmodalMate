import time

from paths import digest, identifier, inside, object_hash, read, save, verify
from policy import enabled, exceeded, independent_progress


class Supervisor:
    def __init__(self, directory, memory):
        self.directory, self.memory = inside(directory), memory
        self.path = self.directory/'state.json'
        self.state = read(self.path)
        self.contract = read(self.directory/'contract.json')
        if object_hash(self.contract)!=self.state['contract_hash']:
            raise ValueError('Task contract changed; start an explicitly new experiment')
        for stage in self.state['stages']:
            attempt=self.latest(stage)
            if attempt and attempt['status'] in ('accepted','awaiting_review','rejected','invalidated'):
                verify(self.directory/attempt['id'],attempt['files'])

    @classmethod
    def create(cls, directory, contract, memory):
        directory = inside(directory)
        directory.mkdir(parents=True, exist_ok=False)
        stages = [identifier(row['id']) for row in contract['stages']]
        if len(stages)!=len(set(stages)) or not stages or any(not row['rubrics'] for row in contract['stages']):
            raise ValueError('Unique stages with nonempty task rubrics required')
        save(directory/'contract.json',contract)
        save(directory/'state.json',dict(contract_hash=object_hash(contract), stages=stages,
            current={stage:None for stage in stages}, attempts=[], reviews=[], issues=[], retrievals=[],
            method_attempts=[], rollbacks=[], events=[], rework_plans=[], started_at=None, status='active'))
        return cls(directory,memory)

    def commit(self):
        save(self.path,self.state,replace=True)

    def remaining_seconds(self):
        started=self.state.get('started_at')
        elapsed=0 if started is None else max(0,time.time()-started)
        limit = self.contract['max_wall_seconds']
        return float('inf') if limit is None else max(0, limit-elapsed)

    def ensure_active(self):
        if self.state['status']!='active':
            raise ValueError('Task paused/completed; no automatic restart: '+self.state['status'])
        if self.state.get('started_at') is None:
            self.state['started_at']=time.time()
            self.commit()
        if enabled(self.contract):
            usage = dict(wall_seconds=max(0, time.time()-self.state['started_at']),
                total_attempts=len(self.state['attempts']),
                diagnostics=sum(row.get('kind') == 'diagnostic' for row in self.state['events']),
                rollbacks=len(self.state['rollbacks']))
            notices = self.state.setdefault('resource_notices', {})
            changed = False
            for key, value in usage.items():
                limit = self.contract['resource_policy']['soft_limits'].get(key)
                if exceeded(value, limit) and key not in notices:
                    notices[key] = dict(observed=value, warning_threshold=limit, action='continue_if_progress')
                    changed = True
            if changed:
                self.commit()
        if self.remaining_seconds()<=0:
            self.pause('paused_time_budget','Total wall-time budget exhausted; keep artifacts and request a reviewed new budget')
            raise ValueError('Total time budget exhausted')

    def pause(self,status,reason):
        self.state.update(status=status,stop_reason=reason)
        self.commit()

    def effective_parameters(self,stage,parameters):
        defaults={'mm':dict(seed=42,steps=28,prompt=self.contract['intent']),
            'trellis':dict(seed=42,sparse_steps=12,shape_steps=12,sparse_guidance=7.5,shape_guidance=7.5)}
        return dict(defaults.get(stage,{}),**parameters)

    def plan_rework(self,issue_id,operation,method_id,parameters,cause,evidence_refs,change,expected_check):
        self.ensure_active()
        issue=next((row for row in self.state['issues'] if row['id']==issue_id),None)
        if issue is None or issue['attempt']!=self.state['current'][issue['stage']]:
            raise ValueError('Plan must address the current failure')
        if not any(row['issue_id']==issue_id for row in self.state['retrievals']):
            raise ValueError('Retrieve memory before planning rework')
        if operation not in ('default','known','novel') or not isinstance(parameters,dict):
            raise ValueError('Explicit rework operation and parameters required')
        if operation=='known':
            self.memory.require(method_id)
        elif method_id:
            raise ValueError('Only known-method plans may specify method_id')
        if not all(isinstance(value,str) and len(value.strip())>=12 for value in (cause,change)):
            raise ValueError('Explain the cause and targeted change, not just retry')
        attempt=self.latest(issue['stage'])
        if not isinstance(evidence_refs,list) or not evidence_refs:
            raise ValueError('At least one current receipt evidence reference is required')
        for reference in evidence_refs:
            value=attempt['receipt']
            for part in reference.split('.'):
                if not isinstance(value,dict) or part not in value:
                    raise ValueError('Evidence reference absent from current receipt: '+reference)
                value=value[part]
        rubrics=next(row['rubrics'] for row in self.contract['stages'] if row['id']==issue['stage'])
        if expected_check not in set(rubrics)|set(attempt['receipt'].get('checks',{})):
            raise ValueError('Expected improvement must name an existing frozen rubric/check')
        previous_review=next((row for row in reversed(self.state['reviews']) if row['attempt']==attempt['id']),None)
        if attempt['status']!='invalidated' and previous_review:
            previous=previous_review['verdicts'].get(expected_check,attempt['receipt'].get('checks',{}).get(expected_check))
            if previous is True:
                raise ValueError('The planned check already passed; target an actual failing requirement')
        if operation=='default' and attempt['status']!='invalidated':
            before=self.effective_parameters(issue['stage'],attempt['parameters'])
            after=self.effective_parameters(issue['stage'],parameters)
            changed={key for key in set(before)|set(after) if before.get(key)!=after.get(key)}
            if not changed or changed<={'seed'}:
                raise ValueError('Unchanged or seed-only retry is not a targeted remedy; diagnose, use an applicable method, or roll back')
        plan=dict(issue_id=issue_id,operation=operation,method_id=method_id or None,parameters=parameters,
                  cause=cause,evidence_refs=evidence_refs,change=change,expected_check=expected_check)
        self.state['rework_plans'].append(plan)
        self.commit()
        return plan

    def latest(self, stage):
        identifier = self.state['current'][stage]
        return next((row for row in self.state['attempts'] if row['id']==identifier),None)

    def upstream(self, stage):
        return self.state['stages'][:self.state['stages'].index(stage)]

    def dependencies(self, stage):
        dependencies = {}
        for parent in self.upstream(stage):
            attempt = self.latest(parent)
            if attempt is None or attempt['status']!='accepted':
                raise ValueError('Upstream review not accepted: '+parent)
            verify(self.directory/attempt['id'], attempt['files'])
            dependencies[parent]=attempt['id']
        return dependencies

    def begin(self, stage, operation, parameters, issue_id=None, method_id=None):
        self.ensure_active()
        if stage not in self.state['stages'] or operation not in ('default','known','novel') or not isinstance(parameters,dict):
            raise ValueError('Invalid stage, operation or parameters')
        dependencies = self.dependencies(stage)
        previous=self.latest(stage)
        if previous and previous['status'] in ('running','awaiting_review','accepted'):
            raise ValueError('Review/rollback required; uncertain or accepted work cannot be silently repeated')
        specification=next(row for row in self.contract['stages'] if row['id']==stage)
        stage_attempts=[row for row in self.state['attempts'] if row['stage']==stage]
        if exceeded(len(stage_attempts), specification['max_attempts']) or exceeded(len(self.state['attempts']), self.contract['max_total_attempts']):
            self.pause('paused_attempt_budget','Persistent attempt budget exhausted; diagnosis/new authorization required, not another automatic retry')
            raise ValueError('Persistent attempt budget exhausted; rollback does not reset it')
        if stage_attempts or operation in ('novel','known'):
            self.authorize_resolution(stage, issue_id, operation, method_id)
        signature=object_hash([stage,operation,self.effective_parameters(stage,parameters) if operation=='default' else parameters,dependencies,method_id])
        if any(row['signature']==signature for row in self.state['attempts']):
            raise ValueError('Identical attempt already tried; diagnose and change the approach')
        plan=None
        if stage_attempts or operation in ('known','novel'):
            plan=next((row for row in reversed(self.state['rework_plans']) if row['issue_id']==issue_id
                and row['operation']==operation and row['method_id']==method_id),None)
            if plan is None or (operation!='novel' and plan['parameters']!=parameters):
                raise ValueError('A matching cause/evidence/change/expected-check rework plan is required')
        key='attempts/'+stage+'_%03d'%len(stage_attempts)
        (self.directory/key).mkdir(parents=True,exist_ok=False)
        attempt=dict(id=key,stage=stage,operation=operation,parameters=parameters,method_id=method_id,
                     issue_id=issue_id,dependencies=dependencies,status='running',signature=signature,files={},rework_plan=plan)
        self.state['attempts'].append(attempt)
        self.state['current'][stage]=key
        self.commit()
        return attempt

    def produced(self, key, files, receipt):
        attempt=next(row for row in self.state['attempts'] if row['id']==key)
        if attempt['status']!='running':
            raise ValueError('Attempt already finished')
        if not files:
            raise ValueError('Empty artifact manifest is not executable evidence')
        verify(self.directory/key,files)
        if receipt.get('artifact_hash')!=object_hash(files):
            raise ValueError('Independent receipt is not tied to these artifacts')
        attempt.update(files=files,receipt=receipt,status='awaiting_review')
        self.commit()

    def inspect(self, stage):
        attempt=self.latest(stage)
        if not attempt or attempt['status']!='awaiting_review':
            raise ValueError('No output awaiting review')
        self.dependencies(stage)
        verify(self.directory/attempt['id'],attempt['files'])
        token=object_hash([attempt['id'],attempt['files'],attempt['receipt'],self.state['contract_hash']])
        attempt['inspection_token']=token
        self.commit()
        return dict(attempt=attempt['id'],stage=stage,inspection_token=token,receipt=attempt['receipt'],
                    rubrics=next(row['rubrics'] for row in self.contract['stages'] if row['id']==stage))

    def review(self, stage, token, verdicts, issues, reason):
        if not isinstance(verdicts,dict) or not isinstance(issues,list) or any(not isinstance(tag,str) or not tag.strip() for tag in issues) or not isinstance(reason,str):
            raise ValueError('Malformed review')
        attempt=self.latest(stage)
        if not attempt or attempt['status']!='awaiting_review' or token!=attempt.get('inspection_token'):
            raise ValueError('Inspect the current artifact before reviewing it')
        self.dependencies(stage)
        verify(self.directory/attempt['id'],attempt['files'])
        rubrics=next(row['rubrics'] for row in self.contract['stages'] if row['id']==stage)
        if set(verdicts)!=set(rubrics) or any(type(value) is not bool for value in verdicts.values()) or not reason.strip():
            raise ValueError('Every frozen rubric needs a concrete pass/fail judgement and explanation')
        passed=all(verdicts.values()) and attempt['receipt'].get('hard_pass') is True and not issues
        attempt['status']='accepted' if passed else 'rejected'
        review=dict(attempt=attempt['id'],verdicts=verdicts,reason=reason,passed=passed,
                    hard_checks=attempt['receipt'].get('checks',{}))
        self.state['reviews'].append(review)
        memory_id=attempt.get('learned_method_id') or attempt.get('method_id')
        if memory_id:
            self.memory.record_outcome(memory_id,dict(session=str(self.directory),attempt=attempt['id'],
                stage=stage,passed=passed,review=review,artifact_hash=object_hash(attempt['files'])))
        issue=None
        if not passed:
            evidence=attempt['receipt'].get('evidence',{})
            issues=list(issues)
            if evidence.get('zero_area_faces',0)>0:
                issues.append('zero_area_face')
            issue=dict(id='issue_%03d'%len(self.state['issues']),stage=stage,attempt=attempt['id'],
                       tags=sorted(set(issues or ['unresolved_quality'])),reason=reason,scope=object_hash(attempt['files']))
            self.state['issues'].append(issue)
            if attempt.get('issue_id'):
                prior=[row for row in self.state['method_attempts'] if row['issue_id']==attempt['issue_id'] and row['status']=='attempted_failed']
                self.state['method_attempts'].extend(dict(row,issue_id=issue['id']) for row in prior)
            if attempt.get('method_id'):
                self.state['method_attempts'].append(dict(issue_id=issue['id'],method_id=attempt['method_id'],
                    status='attempted_failed',receipt=dict(verified_by_executor=True,attempt=attempt['id'],
                    artifact_hash=object_hash(attempt['files']))))
        if all(self.latest(name) and self.latest(name)['status']=='accepted' for name in self.state['stages']):
            self.state['status']='complete'
        elif not passed and attempt.get('rework_plan'):
            target=attempt['rework_plan']['expected_check']
            improved=verdicts.get(target,attempt['receipt'].get('checks',{}).get(target)) is True
            review['targeted_improvement_observed']=improved
            failures=sum(row.get('targeted_improvement_observed') is False for row in self.state['reviews']
                if any(item['id']==row['attempt'] and item['stage']==stage for item in self.state['attempts']))
            if enabled(self.contract):
                previous = next((row for row in reversed(self.state['attempts'])
                    if row['stage'] == stage and row['id'] != attempt['id'] and row.get('receipt')), None)
                evidence = independent_progress(previous['receipt'], attempt['receipt'], self.contract) if previous else dict(observed=False, regressions=[])
                previous_review = next((row for row in reversed(self.state['reviews'][:-1])
                    if previous and row['attempt'] == previous['id']), {})
                rubric_regressed = any(value is True and verdicts.get(key) is not True
                    for key, value in previous_review.get('verdicts', {}).items())
                improved = bool((improved or evidence['observed']) and not evidence['regressions'] and not rubric_regressed)
                review.update(progress_observed=improved, independent_progress=evidence)
                failures = 0
                stage_ids = {row['id'] for row in self.state['attempts'] if row['stage'] == stage}
                for item in reversed(self.state['reviews']):
                    if item['attempt'] not in stage_ids:
                        continue
                    if item.get('passed') or item.get('progress_observed'):
                        break
                    if 'targeted_improvement_observed' in item:
                        failures += 1
            if not improved and failures>=self.contract['max_no_progress_reworks']:
                self.state.update(status='paused_no_progress',stop_reason='Targeted rework did not improve its declared check; preserve failure and request review instead of repeating')
            elif exceeded(sum(row['stage']==stage for row in self.state['attempts']), next(row['max_attempts'] for row in self.contract['stages'] if row['id']==stage)):
                self.state.update(status='paused_attempt_budget',stop_reason='Targeted rework remains unacceptable and stage attempt limit reached; do not automatically loop')
        self.commit()
        if self.state['status']=='complete':
            self.memory.promote_completed(self.directory)
        return dict(passed=passed,issue=issue)

    def retrieve(self, issue_id):
        issue=next((row for row in self.state['issues'] if row['id']==issue_id),None)
        if issue is None or issue['attempt']!=self.state['current'][issue['stage']]:
            raise ValueError('Current issue required')
        matches=self.memory.lookup(issue['stage'],issue['tags'])
        record=dict(issue_id=issue_id,scope=issue['scope'],methods=matches)
        if enabled(self.contract):
            previous = next((row for row in reversed(self.state['retrievals']) if row == record), None)
            if previous is not None:
                return dict(previous, cached=True)
        self.state['retrievals'].append(record)
        self.commit()
        return record

    def authorize_resolution(self, stage, issue_id, operation, method_id=None):
        issue=next((row for row in self.state['issues'] if row['id']==issue_id),None)
        if issue is None or issue['stage']!=stage or issue['attempt']!=self.state['current'][stage]:
            raise ValueError('Current stage failure/rollback issue required')
        retrieval=next((row for row in reversed(self.state['retrievals']) if row['issue_id']==issue_id),None)
        if retrieval is None:
            raise ValueError('Retrieve existing experience before any rework or invention')
        required=[row for row in retrieval['methods'] if row['relevant'] and row['operation']]
        finished={row['method_id'] for row in self.state['method_attempts'] if row['issue_id']==issue_id
                  and row['status'] in ('not_applicable','attempted_failed','diagnostic_completed') and row.get('receipt')}
        outstanding=[row['id'] for row in required if row['id'] not in finished]
        if operation=='known':
            if method_id not in [row['id'] for row in retrieval['methods'] if row['operation']]:
                raise ValueError('Known method must come from the current retrieval')
        elif outstanding:
            raise ValueError('Existing remedies must be checked/tried first: '+','.join(outstanding))

    def method_outcome(self, issue_id, method_id, status, receipt):
        if status not in ('not_applicable','attempted_failed','diagnostic_completed') or not receipt.get('verified_by_executor'):
            raise ValueError('Model assertion cannot dismiss an existing method')
        self.state['method_attempts'].append(dict(issue_id=issue_id,method_id=method_id,status=status,receipt=receipt))
        self.memory.record_outcome(method_id,dict(session=str(self.directory),issue_id=issue_id,status=status,receipt=receipt))
        self.commit()

    def rollback(self, from_stage, target, reason, tags=None):
        self.ensure_active()
        source=self.latest(from_stage)
        if source is None or source['status']!='rejected' or not reason.strip():
            raise ValueError('A reviewed failure and upstream diagnosis are required')
        if target not in self.upstream(from_stage):
            raise ValueError('Rollback must target an actual ancestor')
        repeated = any(row['target']==target for row in self.state['rollbacks'])
        if enabled(self.contract):
            repeated = any(row['target'] == target and row['source'] == source['id'] for row in self.state['rollbacks'])
        if exceeded(len(self.state['rollbacks']), self.contract['max_rollbacks']) or repeated:
            self.pause('paused_rollback_budget','Repeated/excessive rollback refused; no upstream/downstream cycling')
            raise ValueError('Rollback budget exhausted or same upstream target already revisited')
        affected=self.state['stages'][self.state['stages'].index(target):]
        if any(self.latest(stage) and self.latest(stage)['status']=='running' for stage in affected):
            raise ValueError('Reconcile running attempt before rollback')
        created=[]
        for stage in affected:
            attempt=self.latest(stage)
            if attempt:
                if attempt['status']=='running':
                    raise ValueError('Reconcile running attempt before rollback')
                attempt['previous_status']=attempt['status']
                attempt['status']='invalidated'
                issue=dict(id='issue_%03d'%len(self.state['issues']),stage=stage,attempt=attempt['id'],
                    tags=(tags or ['upstream_quality']) if stage==target else ['upstream_invalidated'],
                    reason=reason,scope=object_hash(attempt['files']))
                self.state['issues'].append(issue)
                created.append(issue)
        self.state['rollbacks'].append(dict(source=source['id'],target=target,reason=reason,invalidated=affected))
        self.state['status']='active'
        self.commit()
        return created[0]
