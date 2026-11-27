import copy

from .schema import OWNERS, STAGES
from .storage import object_hash


VERSION = 'evidence_bounded_v2'
KEY = 'bounded_recovery_v1'
LIMITS = dict(total=3, per_issue=2, mm=1, local_without_improvement=2, extra_local=1)
KINDS = ('technical', 'relation_uncertain', 'local_geometry', 'body_contradiction',
    'missing_structure', 'severe_deformation', 'invalid_material')
MAJOR = ('body_contradiction', 'missing_structure', 'severe_deformation', 'invalid_material')
EDITS = ('calibration_proposal', 'novel', 'known', 'geometry_prior')


class RecoveryLimit(ValueError):
    pass


INSTRUCTIONS = '''Evidence-bounded recovery replaces compulsory producer rollback.
Escalation and consultation do NOT invalidate accepted artifacts. Preserve accepted MM, raw TRELLIS,
cleanup, scale and solid within their proven scope; accepted visible structure does not prove a hidden
endpoint or an assembly correspondence. Failed pose/candidate hypotheses do not prove upstream defects.
For small supported defects prefer existing local repair; for relation uncertainty reconsider correspondence
or pose. Global may resume, consult read-only, select the nearest evidence-proven producer, or finish the case.
Do not regenerate or re-render an accepted proposal merely to reconsider it. Current artifacts and read-only
views remain available. Never change geometry to repair an API, code, memory or inspector failure.
Use recovery_assessment inline with the existing action: issue_id from bounded_recovery (or current),
failure_kind, responsible_stage, local_repair_status, evidence_ids, defect, repair_reason, alternative_method,
upstream_defect_confirmed. Evidence must be current and authorized for your role. To reopen accepted
upstream geometry cite NEW completed diagnostic/failed independent evidence beyond its acceptance, a
specific confirmed defect, and why safe downstream repair is unavailable. For MM/TRELLIS this must be
a major actual body/structure/material defect, not unknown connectivity or an unsuccessful mating guess.
Global still owns rollback; it does not need to implement the upstream solver. Never invent proof to unlock it.
The controller supplies preserved stages, impact previews and cumulative limits: three recoveries per run,
two per issue, and one returning to MM. Same-stage whole-object regeneration and restore_version are
counted too; a rollback plus its first replacement is one recovery, not two. Initial generation, read-only
consultation, bounded local edits and technical recovery are not business rollbacks. No reset on a new ID,
new diagnostic, new wording, intermediate acceptance or restart. Only resolving the original blocker with
current independent checks closes its issue. Root stage acceptance does not resolve downstream fit.
After two local edits without verified improvement global must decide responsibility, NOT automatically
rollback. At most one additional local trial needs new evidence and a materially different alternative_method.
A justified counted upstream recovery starts its own bounded local repair chain; preserve the prior failed
chain, the same unresolved issue, its one-extra-trial allowance and ALL cumulative recovery counts.
If no supported repair or justified permitted rollback remains, global pause_task WITHOUT resume_plan
ends this case as assembly_not_completed (not a proof of physical impossibility). Do not ask for quota
extensions or another rerun to bypass recovery limits. Let the last authorized branch finish its checks;
merely reaching a limit does not stop a progressing calculation. Uncertain execution/shared faults remain
technical stops, not geometry verdicts. Never weaken final acceptance, B/GT isolation or role evidence rules.
'''


def enabled(state):
    return getattr(state, 'spec', {}).get('workflow_convergence_v1', {}).get('upstream_recovery') == VERSION


def data(state):
    return state.data.get('workflow', {}).get(KEY, {})


def terminal(state):
    return data(state).get('outcome', {}).get('terminal', False)


def active_issue(state):
    store = data(state)
    return next((row for row in store.get('issues', []) if row['id'] == store.get('active_issue')), None)


def initialize(state):
    workflow = state.data.setdefault('workflow', {})
    if KEY in workflow:
        return workflow[KEY]
    records = []
    for transaction in state.data.get('transactions', []):
        result = transaction.get('result') or {}
        if transaction.get('action') in ('rollback', 'restore_version') and result.get('status') in ('rolled_back', 'restore_requires_fresh_plan'):
            records.append(dict(id='transaction:' + str(transaction['id']), issue_id='recovery_000',
                target=transaction['arguments'].get('target', 'repair'), kind=transaction['action'], legacy=True,
                at=transaction.get('finished_at', transaction.get('started_at', 0))))
    if not records:
        for index, record in enumerate(workflow.get('producer_rollbacks', [])):
            records.append(dict(id='legacy:' + str(index), issue_id='recovery_000',
                target=record['target'], kind='rollback', legacy=True, at=record.get('at', 0)))
    previous, consumed = {}, set()
    for attempt in state.data.get('attempts', []):
        stage = attempt['stage']
        prior = previous.get(stage)
        intervening = [row for row in records if row['kind'] != 'regeneration'
            and row['id'] not in consumed and row['target'] == stage
            and row['at'] <= attempt.get('started_at', 0)
            and (not prior or row['at'] >= prior.get('started_at', 0))]
        consumed.update(row['id'] for row in intervening)
        if is_regeneration(stage, attempt.get('operation'), prior, attempt.get('dependencies', {})) and not intervening:
            records.append(dict(id='attempt:' + attempt['id'], issue_id='recovery_000',
                target=stage, kind='regeneration', legacy=True, at=attempt.get('started_at', 0)))
        previous[stage] = attempt
    issues = []
    if records:
        prior = workflow.get('producer_rollbacks', [])
        source = prior[0].get('source_stage') if prior else None
        source = source if source in STAGES else state.next_stage() or 'assembly'
        issues.append(dict(id='recovery_000', source_stage=source, status='open', local_reviews=[],
            consecutive_no_improvement=0, extra_issued=False, extra_active=False,
            evidence_seen=[], assessments=[], defect_ids=[], legacy=True))
    workflow[KEY] = dict(version=VERSION, limits=dict(LIMITS), recoveries=records, issues=issues,
        active_issue=issues[0]['id'] if issues else None, accepted={}, generation_credit=None)
    capture_accepted(state)
    return workflow[KEY]


def technical_attempt(attempt):
    receipt = (attempt or {}).get('receipt', {})
    return (receipt.get('checks', {}).get('worker_completed') is False
        or bool(receipt.get('evidence', {}).get('error_type'))
        or bool(receipt.get('evidence', {}).get('worker_exit_code'))
        or receipt.get('authored_acceptance', {}).get('technical_failure_kind')
            in ('measurement_repeatability', 'acceptance_program_error'))


def is_regeneration(stage, operation, prior, dependencies):
    return (stage in ('mm', 'trellis') and bool(prior) and operation not in (*EDITS, 'reinspect')
        and prior.get('dependencies', {}) == dependencies and not technical_attempt(prior))


def is_local_edit(state, stage, operation):
    from .solid_preparation import enabled as preservation_enabled
    return operation in EDITS or (stage == 'solid' and operation == 'default' and preservation_enabled(state.spec))


def ensure_issue(state):
    store = initialize(state)
    issue = active_issue(state)
    if issue:
        return issue
    identity = 'recovery_%03d' % len(store['issues'])
    pending = state.data.get('pending') or {}
    stage = pending.get('from_stage') or state.next_stage() or 'assembly'
    ledger = state.services.recovery.ledger
    issue = dict(id=identity, source_stage=stage, status='open', local_reviews=[],
        consecutive_no_improvement=0, extra_issued=False, extra_active=False,
        evidence_seen=[], assessments=[], defect_ids=[key for key, row in ledger(state).items()
            if not row.get('closed_at')])
    store['issues'].append(issue)
    store['active_issue'] = identity
    return issue


def capture_accepted(state):
    store = data(state)
    if not store:
        return
    for stage in STAGES:
        attempt = state.latest(stage)
        if not attempt or attempt['status'] != 'accepted':
            continue
        identity = attempt['id']
        if identity not in store['accepted']:
            reviews = [row.get('finished_at', 0) for row in state.data.get('transactions', [])
                if row.get('action') == 'review_stage' and (row.get('arguments') or {}).get('token') == attempt.get('artifact_hash')
                and (row.get('result') or {}).get('status') == 'accepted']
            accepted_at = max(reviews or [(attempt.get('review') or {}).get('reviewed_at', attempt.get('finished_at', 0))])
            store['accepted'][identity] = dict(stage=stage, artifact_hash=attempt.get('artifact_hash'),
                scope='Stage-specific independent checks and owner review; not unproven hidden shape or joint fit',
                diagnostic_ids=[row['id'] for row in state.data.get('diagnostics', [])
                    if not accepted_at or row.get('finished_at', row.get('started_at', 0)) <= accepted_at],
                review=copy.deepcopy(attempt.get('review')), dependencies=copy.deepcopy(attempt.get('dependencies', {})))


def counts(state, issue=None):
    records = data(state).get('recoveries', [])
    identity = (issue or active_issue(state) or {}).get('id')
    return dict(total=len(records), per_issue=sum(row['issue_id'] == identity for row in records),
        mm=sum(row['target'] == 'mm' for row in records))


def remaining(state, issue=None):
    return {key: max(0, LIMITS[key] - value) for key, value in counts(state, issue).items()}


def impact(state, target):
    changed = {target}
    if target == 'repair':
        changed.add('assembly')
    affected_ids = set()
    for stage in STAGES:
        attempt = state.latest(stage)
        if not attempt:
            continue
        if stage in changed or any(identity in affected_ids for identity in attempt.get('dependencies', {}).values()):
            changed.add(stage)
            affected_ids.add(attempt['id'])
    return dict(target=target, invalidate=[stage for stage in STAGES if stage in changed],
        preserved=[stage for stage in STAGES if stage not in changed
            and state.latest(stage) and state.latest(stage)['status'] == 'accepted'])


def option(state):
    issue = active_issue(state)
    left = remaining(state, issue)
    stage = state.next_stage()
    targets = []
    if stage and not terminal(state) and left['total'] and left['per_issue']:
        for target in STAGES[:STAGES.index(stage) + 1]:
            if target == 'mm' and not left['mm']:
                continue
            attempt = state.latest(target)
            from .recovery_choice import enabled as choice_enabled
            if attempt and (target != stage or target in ('mm', 'trellis') or choice_enabled(state)):
                targets.append(dict(stage=target, owner=OWNERS[target], impact=impact(state, target),
                    requires_current_responsibility_evidence=True))
    return dict(required=False, targets=targets, source_stage=stage, input_key=None,
        issue_id=(issue or {}).get('id', 'current'), used=counts(state), remaining=left, limits=dict(LIMITS),
        local_without_improvement=(issue or {}).get('consecutive_no_improvement', 0),
        extra_local_used=(issue or {}).get('extra_issued', False),
        accepted_upstream=[dict(stage=name, artifact=state.latest(name)['id'],
            artifact_hash=state.latest(name).get('artifact_hash'), acceptance_scope='stage-only, not unresolved mating identity')
            for name in STAGES if state.latest(name) and state.latest(name)['status'] == 'accepted'],
        terminal=terminal(state), outcome=data(state).get('outcome'), automatic_acceptance=False, usage_reset=False,
        next_action='Keep valid upstream. Diagnose responsibility, repair locally, evidence-bound nearest rollback, or finish_case.')


def public_context(state, role):
    result = option(state)
    issue = active_issue(state)
    if role == 'global' and issue:
        result['current_problem_and_failed_methods'] = copy.deepcopy(issue)
    if role != 'global':
        result.pop('outcome', None)
        result['accepted_upstream'] = [row for row in result['accepted_upstream'] if OWNERS[row['stage']] == role]
    from .recovery_dispatch import context
    authorization = context(state, role)
    if authorization:
        result['authorized_first_replacement'] = authorization
    return result


def schema(state, role, action, result):
    if not enabled(state):
        return
    supported = ('rollback', 'restore_version', 'escalate', 'resume_specialist', 'pause_task',
        'execute_stage', 'execute_known')
    if action not in supported:
        return
    contracts = state.services.recovery.contracts
    from .recovery_choice import recovery_evidence
    available = recovery_evidence(state, role, state.services.recovery.evidence(state))
    forwardable = state.services.recovery.forwardable
    permitted = available if role == 'global' else forwardable(state, role)
    owned = {row['id'] for row in state.data.get('diagnostics', []) if row.get('owner') == role}
    references = [identity for identity, row in available.items()
        if identity in permitted and (role == 'global' or identity in owned or OWNERS.get(row.get('stage')) == role)]
    from .recovery_dispatch import grant
    replacement = grant(state, role) if action in ('execute_stage', 'execute_known') else None
    if replacement:
        references = sorted(replacement['binding']['evidence'])
    fields = dict(issue_id=contracts.field('string', enum=sorted({'current', option(state)['issue_id']})),
        failure_kind=contracts.field('string', enum=list(KINDS)),
        responsible_stage=contracts.field('string', enum=list(STAGES)),
        local_repair_status=contracts.field('string', enum=['available', 'exhausted', 'uncertain', 'not_applicable']),
        evidence_ids=contracts.field('array', maxItems=8, uniqueItems=True,
            items=contracts.field('string', enum=references)),
        defect=contracts.NONEMPTY, repair_reason=contracts.NONEMPTY,
        alternative_method=contracts.TEXT, upstream_defect_confirmed=contracts.BOOLEAN)
    from .recovery_choice import extend_schema
    extend_schema(state, role, action, fields)
    result['properties']['recovery_assessment'] = contracts.closed(fields)
    result['properties']['recovery_assessment']['description'] = (
        'Required inline for rollback, restore, escalation, global final stop, and same-input whole-object regeneration. '
        'Not required for initial generation, downstream rebuild, inspection retry or a supported local edit.')
    if replacement:
        result['properties']['recovery_assessment']['description'] = (
            'Omit for this already authorized first replacement. The controller reuses the bound global decision; '
            'historical evidence is not current geometry evidence. Empty evidence_ids is allowed only here.')
    local_decision = action == 'resume_specialist' and (active_issue(state) or {}).get('consecutive_no_improvement', 0) >= 2
    if (action in ('rollback', 'restore_version', 'escalate') or action == 'pause_task' and role == 'global'
            or local_decision):
        result['required'].append('recovery_assessment')
    if action == 'rollback':
        result['properties']['target'] = contracts.field('string', enum=[row['stage'] for row in option(state)['targets']])


def validate_assessment(state, role, value):
    if not isinstance(value, dict) or value.get('failure_kind') not in KINDS:
        raise ValueError('Current recovery_assessment is required; do not infer upstream responsibility from failure alone')
    issue = ensure_issue(state)
    if value.get('issue_id') not in ('current', issue['id']):
        raise ValueError('Keep the current controller-issued problem ID; renaming cannot reset recovery counts')
    from .recovery_choice import recovery_evidence
    available = recovery_evidence(state, role, state.services.recovery.evidence(state))
    references = state.services.recovery.references(value.get('evidence_ids'), available, required=value['failure_kind'] != 'technical')
    forwardable = state.services.recovery.forwardable
    if role != 'global' and not set(references) <= set(forwardable(state, role)):
        raise PermissionError('Recovery assessment cannot expose partner evidence to MM/TRELLIS')
    owned = {row['id'] for row in state.data.get('diagnostics', []) if row.get('owner') == role}
    if role != 'global' and any(identity not in owned and OWNERS.get(available[identity].get('stage')) != role
            for identity in references):
        raise PermissionError('Recovery assessment cannot widen evidence visibility')
    if value.get('responsible_stage') not in STAGES or not value.get('defect') or not value.get('repair_reason'):
        raise ValueError('Describe a current defect, nearest responsibility and repair feasibility')
    return dict(value, issue_id=issue['id'])


def check_budget(state, target):
    left = remaining(state)
    if not left['total'] or not left['per_issue'] or target == 'mm' and not left['mm']:
        raise RecoveryLimit('Recovery limit reached; preserve the current branch, use permitted local repair or finish_case. '
            'Do not regenerate or request another rerun to reset counts')


def check_responsibility(state, target, assessment):
    from . import recovery_choice
    if recovery_choice.enabled(state):
        recovery_choice.check(state, target, assessment)
        return
    if assessment['failure_kind'] == 'technical':
        raise ValueError('Technical faults recover in place; do not invalidate geometry')
    if assessment['responsible_stage'] != target:
        raise ValueError('Rollback must use the nearest declared responsible stage')
    if STAGES.index(target) < STAGES.index('candidates'):
        if not assessment.get('upstream_defect_confirmed'):
            raise ValueError('No confirmed upstream defect: preserve the accepted upstream artifact')
        if assessment['failure_kind'] == 'relation_uncertain':
            raise ValueError('Uncertain correspondence is not an upstream geometry defect')
        if assessment['local_repair_status'] not in ('exhausted', 'not_applicable'):
            raise ValueError('Supported local repair takes priority over destructive upstream rework')
        if target in ('mm', 'trellis') and assessment['failure_kind'] not in MAJOR:
            raise ValueError('Reopening MM/TRELLIS needs a specific major body/structure defect')
    attempt = state.latest(target)
    if not attempt:
        return
    approved = data(state).get('accepted', {}).get(attempt['id'])
    if approved and STAGES.index(target) < STAGES.index('candidates'):
        diagnostics = {row['id']: row for row in state.data.get('diagnostics', [])}
        fresh = [identity for identity in assessment['evidence_ids'] if identity in diagnostics
            and identity not in approved['diagnostic_ids']
            and diagnostics[identity].get('scope') == state.scope()]
        if not fresh:
            raise ValueError('Reopening accepted upstream requires new current diagnostic evidence beyond its acceptance')


def transaction_key(state, action):
    rows = state.data.get('transactions', [])
    if rows and rows[-1].get('status') in ('started', 'reserved'):
        return 'transaction:' + str(rows[-1]['id']) + ':' + action
    return 'direct:' + str(len(data(state).get('recoveries', []))) + ':' + action


def before_action(state, role, action, arguments):
    store = initialize(state)
    reconcile_review(state)
    if terminal(state):
        raise PermissionError('This case has a final unsuccessful outcome; no automatic resume or replay')
    store.pop('action_assessment', None)
    store.pop('pending_extra', None)
    store.pop('pending_technical', None)
    store.pop('intent', None)
    store['action_method'] = object_hash([action, arguments.get('operation'), arguments.get('code'),
        arguments.get('id'), arguments.get('parameters')]) if action in ('execute_stage', 'execute_known') else None
    from . import recovery_choice
    if recovery_choice.enabled(state) and action in ('execute_stage', 'execute_known'):
        from .technical_revision import enabled as revision_enabled, resolved_arguments
        resolved = resolved_arguments(state, arguments) if revision_enabled(state) else arguments
        store['action_method'] = recovery_choice.method_fingerprint(action, resolved)
    from .technical_revision import register_program
    register_program(state, arguments)
    from .recovery_dispatch import assessment as replacement_assessment
    inherited = replacement_assessment(state, role, action, arguments)
    assessment = inherited or arguments.get('recovery_assessment')
    if assessment is not None and inherited is None:
        assessment = validate_assessment(state, role, assessment)
    if action in ('rollback', 'restore_version'):
        if role != 'global' or not state.data.get('pending'):
            raise PermissionError('Only pending global coordination may reopen a stage')
        assessment = validate_assessment(state, role, assessment)
        target = arguments.get('target', 'repair')
        check_responsibility(state, target, assessment)
        try:
            check_budget(state, target)
        except RecoveryLimit:
            finish_case(state, assessment, '装配未成功：恢复次数耗尽；当前分支仍需要新的上游恢复')
            state.commit()
            return dict(status='assembly_not_completed', final_case_failure=True,
                recovery_outcome=store['outcome'], new_evidence=False)
        store['intent'] = dict(action=action, target=target, assessment=assessment,
            transaction_key=transaction_key(state, action), impact=impact(state, target))
    elif action == 'resume_specialist':
        issue = active_issue(state)
        from .continuation import alternative_resume
        if arguments.get('diagnosis_only') is True:
            from .readonly import prepare_resume
            from .scale_scope import review_resume
            if review_resume(state, arguments):
                store['pending_technical'] = prepare_resume(state, role, assessment, review_only=True)
            else:
                store['pending_technical'] = prepare_resume(state, role, assessment)
        elif issue and issue['consecutive_no_improvement'] >= 2 and not alternative_resume(state, assessment):
            assessment = validate_assessment(state, role, assessment)
            from .continuation import enabled as continuation_enabled
            baseline = issue.get('repair_evidence', issue['evidence_seen']) if continuation_enabled(state) else issue['evidence_seen']
            from .technical_revision import enabled as revision_enabled, consumed_evidence
            if revision_enabled(state):
                baseline = consumed_evidence(state, issue)
            fresh = set(assessment['evidence_ids']) - set(baseline)
            diagnostics = {row['id'] for row in state.data.get('diagnostics', [])}
            old_methods = {row.get('alternative_method') for row in issue.get('executed_extra_trials', [])}
            if not revision_enabled(state):
                old_methods = {row.get('alternative_method') for row in issue['assessments'] if row.get('alternative_method')}
            if (issue['extra_issued'] or not fresh.intersection(diagnostics)
                    or not assessment.get('alternative_method') or assessment['alternative_method'] in old_methods
                    or assessment['local_repair_status'] != 'available'):
                raise ValueError('Two non-improving local trials: one extra trial needs NEW evidence and a different method; otherwise justified rollback or finish_case')
            store['pending_extra'] = assessment
    elif action == 'pause_task' and role == 'global':
        assessment = validate_assessment(state, role, assessment)
        if assessment['failure_kind'] != 'technical' and arguments.get('resume_plan') is not None:
            raise ValueError('A final geometry/evidence failure cannot schedule another automatic recovery route')
    elif action == 'escalate':
        assessment = validate_assessment(state, role, assessment)
    if action == 'review_stage':
        store['pending_review'] = dict(role=role, stage=arguments['stage'], token=arguments['token'])
    if assessment is not None:
        store['action_assessment'] = assessment
    state.commit()


def record_recovery(state, identity, target, kind, assessment):
    store = initialize(state)
    if any(row['id'] == identity for row in store['recoveries']):
        return
    check_budget(state, target)
    issue = ensure_issue(state)
    store['recoveries'].append(dict(id=identity, issue_id=issue['id'], target=target, kind=kind,
        assessment=copy.deepcopy(assessment), usage_reset=False))
    issue.setdefault('prior_local_chains', []).append(dict(recovery_id=identity,
        consecutive_no_improvement=issue['consecutive_no_improvement'], review_count=len(issue['local_reviews'])))
    issue.update(consecutive_no_improvement=0, extra_active=False)


def rollback(state, role, target, reason, directive):
    store = initialize(state)
    intent = store.get('intent')
    if (role != 'global' or not state.data.get('pending') or not intent or intent['target'] != target
            or intent['transaction_key'] != transaction_key(state, intent['action'])):
        raise PermissionError('Destructive rollback needs the current evidence-bound global recovery intent')
    check_responsibility(state, target, intent['assessment'])
    effect = impact(state, target)
    record_recovery(state, intent['transaction_key'], target, intent['action'], intent['assessment'])
    for stage in effect['invalidate']:
        attempt = state.latest(stage)
        if attempt:
            attempt['status'] = 'invalidated'
    for owner, stage in (('mm', 'mm'), ('trellis', 'solid'), ('assembly', 'assembly')):
        if stage in effect['invalidate']:
            state.data['handoffs'].pop(owner, None)
    if any(stage in effect['invalidate'] for stage in ('mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair')):
        for region in state.data.get('regions', []):
            region['status'] = 'invalidated'
    collaboration = state.services.recovery.collaboration
    if 'assembly' in effect['invalidate'] and collaboration.enabled(state):
        collaboration.invalidate_preference(state)
    state.data['events'].append(dict(kind='rollback', target=target, reason=reason, directive=directive,
        recovery_id=intent['transaction_key'], issue_id=intent['assessment']['issue_id'], impact=effect))
    store['generation_credit'] = dict(stage=target, recovery_id=intent['transaction_key'])
    from .recovery_dispatch import capture
    capture(state)
    store['intent'] = None
    state.data.update(pending=None, directive=directive)
    state.commit()


def before_begin(state, stage, operation, plan):
    store = initialize(state)
    from . import recovery_choice
    recovery_choice.prevent_repeat(state, stage, operation)
    if terminal(state):
        raise PermissionError('Final unsuccessful cases cannot execute another attempt')
    prior = state.latest(stage)
    issue = active_issue(state)
    from .continuation import new_candidate_branch
    candidate_branch = new_candidate_branch(state, stage) if stage in ('candidates', 'assembly') and operation in EDITS else False
    if prior and is_local_edit(state, stage, operation) and issue and issue['consecutive_no_improvement'] >= 2 and not issue['extra_active'] and not candidate_branch:
        raise ValueError('Local repair has no remaining unsupported trial; ask global for a supported decision or finish_case')
    fingerprint = store.get('action_method')
    if issue and issue.get('extra_active') and fingerprint in {row.get('method_fingerprint') for row in issue['local_reviews']}:
        raise ValueError('The extra local trial cannot repeat the same failed executable method with a renamed description')
    dependencies = {name: state.data['current'][name] for name in STAGES[:STAGES.index(stage)]}
    whole = is_regeneration(stage, operation, prior, dependencies)
    credit = store.get('generation_credit')
    from .recovery_dispatch import enabled as dispatch_enabled, grant
    if credit and credit['stage'] == stage and dispatch_enabled(state):
        grant(state, OWNERS[stage], stage)
    if whole and not (credit and credit['stage'] == stage):
        if recovery_choice.enabled(state):
            raise PermissionError('Whole-object regeneration requires a global recovery authorization')
        assessment = validate_assessment(state, OWNERS[stage], store.get('action_assessment'))
        check_budget(state, stage)
        check_responsibility(state, stage, assessment)
        record_recovery(state, 'attempt:' + stage + '_%03d' % sum(row['stage'] == stage for row in state.data['attempts']),
            stage, 'regeneration', assessment)
    if credit and credit['stage'] == stage and operation != 'reinspect' and not dispatch_enabled(state):
        store['generation_credit'] = None
    from .technical_revision import before_correction
    before_correction(state, stage, operation, plan)
    identity = stage + '_%03d' % sum(row['stage'] == stage for row in state.data['attempts'])
    store.setdefault('attempt_methods', {})[identity] = fingerprint
    from .continuation import enabled as continuation_enabled
    from .technical_revision import enabled as revision_enabled
    if (continuation_enabled(state) or revision_enabled(state)) and issue and is_local_edit(state, stage, operation):
        issue['repair_evidence'] = sorted({row['id'] for row in state.data.get('diagnostics', [])
            if row.get('status') == 'completed'})
        if revision_enabled(state) and issue.get('extra_active'):
            issue.update(extra_issued=True, extra_active=False)
            issue.setdefault('executed_extra_trials', []).append(dict(attempt=identity,
                method_fingerprint=fingerprint, **issue.pop('extra_assessment', {})))


def verified_improvement(attempt):
    report = attempt.get('geometry_review', {}).get('report', {})
    defects = report.get('defects', [])
    return bool(defects) and all(row.get('progress') == 'improved' and row.get('metric_ids') for row in defects)


def finish_case(state, assessment, reason):
    store = initialize(state)
    from .continuation import stop_disposition
    if stop_disposition(state, assessment) == 'needs_evidence':
        store['outcome'] = dict(terminal=False, status='needs_evidence', completion=False,
            reason_code='missing_evidence_not_failed_assembly', reason=reason,
            assessment=copy.deepcopy(assessment), counts=counts(state), physical_impossibility_claimed=False)
        state.data.update(status='paused_needs_evidence', stop_reason=reason)
        return
    store['outcome'] = dict(terminal=True, status='assembly_not_completed', completion=False,
        reason_code='recovery_limit_or_evidence_exhausted', reason=reason, issue_id=assessment['issue_id'],
        counts=counts(state), assessment=copy.deepcopy(assessment), physical_impossibility_claimed=False)
    workflow = state.data['workflow']
    for key in ('queued_strategy', 'defer_after_commit'):
        previous = workflow.pop(key, None)
        if previous:
            store.setdefault('cancelled_deferred_routes', []).append(previous)
    state.data.update(status='paused_needs_evidence', stop_reason=reason)


def stop(state, reason):
    assessment = data(state).get('action_assessment')
    if not assessment:
        raise ValueError('A classified current recovery assessment is required to stop')
    if assessment['failure_kind'] == 'technical':
        state.data.update(status='paused_technical_recovery', stop_reason=reason,
            execution_failure=dict(category='technical_recovery_unresolved', scope='case', retryable=False,
                geometry_verdict='not_established'))
    else:
        finish_case(state, assessment, reason)


def after_action(state, role, action, arguments, result, before):
    store = initialize(state)
    capture_accepted(state)
    assessment = store.pop('action_assessment', None)
    if assessment:
        issue = ensure_issue(state)
        issue['assessments'].append(copy.deepcopy(assessment))
        issue['evidence_seen'] = sorted(set(issue['evidence_seen']) | set(assessment['evidence_ids']))
    if action == 'escalate' and (not assessment or assessment['failure_kind'] != 'technical'):
        ensure_issue(state)
    if action == 'resume_specialist' and result.get('status') == 'specialist_resumed':
        technical = store.pop('pending_technical', None)
        if technical:
            if technical.get('kind') == 'geometry_readonly':
                from .readonly import store as readonly_store
                readonly_store(state)['grant'] = technical
            else:
                from technical_diagnostics_v1 import KEY
                state.data.setdefault('workflow', {})[KEY] = technical
        extra = store.pop('pending_extra', None)
        if extra:
            issue = ensure_issue(state)
            from .technical_revision import enabled as revision_enabled
            issue.update(extra_active=True)
            if revision_enabled(state):
                issue['extra_assessment'] = copy.deepcopy(extra)
            else:
                issue['extra_issued'] = True
    if action == 'review_stage' and result.get('status') in ('accepted', 'rejected'):
        attempt = state.latest(arguments['stage'])
        technical = technical_attempt(attempt)
        issue = active_issue(state)
        if result['status'] == 'rejected' and not technical:
            issue = ensure_issue(state)
            if is_local_edit(state, attempt['stage'], attempt.get('operation')) and attempt['id'] not in {row['attempt'] for row in issue['local_reviews']}:
                improved = verified_improvement(attempt)
                from .continuation import enabled as continuation_enabled
                if continuation_enabled(state):
                    from .progress import evaluate
                    progress = evaluate(state, attempt, issue)
                    issue.setdefault('progress', []).append(dict(attempt=attempt['id'], **progress))
                    improved = progress['improved']
                issue['local_reviews'].append(dict(attempt=attempt['id'], artifact_hash=attempt.get('artifact_hash'), improved=improved,
                    method_fingerprint=store.get('attempt_methods', {}).get(attempt['id'])))
                issue['evidence_seen'] = sorted(set(issue['evidence_seen'])
                    | {row['id'] for row in state.data.get('diagnostics', []) if row.get('status') == 'completed'})
                issue['consecutive_no_improvement'] = 0 if improved else issue['consecutive_no_improvement'] + 1
                issue['extra_active'] = False
                if issue['consecutive_no_improvement'] >= 2:
                    state.data['pending'] = dict(kind='escalation', from_stage=arguments['stage'], source_role=role,
                        reason='Two local repairs without verified improvement; decide responsibility, do not force rollback',
                        local_repair_status='uncertain', bounded_issue=issue['id'])
        if issue and result['status'] == 'accepted' and arguments['stage'] == issue['source_stage']:
            ledger = state.services.recovery.ledger
            defects = ledger(state)
            closed = all(defects.get(identity, {}).get('closed_at') for identity in issue['defect_ids'])
            if closed and arguments['stage'] != 'assembly' and attempt.get('receipt', {}).get('hard_pass'):
                issue.update(status='resolved', resolved_by=attempt['id'])
                store['active_issue'] = None
    if action == 'pause_task' and role == 'global' and assessment and assessment['failure_kind'] != 'technical':
        finish_case(state, assessment, arguments['reason'])
        result.update(final_case_failure=store['outcome']['terminal'], recovery_outcome=store['outcome'])
    if action == 'approve_handoff' and state.data['status'] == 'complete':
        issue = active_issue(state)
        if issue:
            issue.update(status='resolved', resolved_by='final_delivery_acceptance')
            store['active_issue'] = None
    if action in ('rollback', 'restore_version'):
        result['recovery_budget'] = option(state)
    if action == 'review_stage' and result.get('status') in ('accepted', 'rejected'):
        store.pop('pending_review', None)
    state.commit()


def reconcile_review(state):
    pending = data(state).get('pending_review')
    if not pending:
        return
    attempt = state.latest(pending['stage'])
    if not attempt or attempt.get('artifact_hash') != pending['token'] or attempt['status'] not in ('accepted', 'rejected'):
        return
    if pending['stage'] in ('trellis', 'solid', 'repair'):
        report = attempt.get('geometry_review', {})
        if report.get('artifact_hash') != pending['token'] or report.get('verdict') != attempt['status']:
            return
    saved_assessment = data(state).pop('action_assessment', None)
    after_action(state, pending['role'], 'review_stage', dict(stage=pending['stage']), dict(status=attempt['status']), None)
    if saved_assessment:
        data(state)['action_assessment'] = saved_assessment
    state.commit()
