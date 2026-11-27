from common import OWNERS, STAGES, object_hash


from workflow_bounded_recovery_v1 import VERSION, INSTRUCTIONS

LEGACY_VERSION = 'producer_boundary_v1'
LEGACY_INSTRUCTIONS = '''Cross-stage recovery restores the original specialist -> global -> producer rollback architecture.
It applies to MM, TRELLIS, cleanup, scale, solid, candidates, repair and assembly, not only 3D solidification.
A downstream rejection is not by itself proof that MM or raw generation is wrong. Recover infrastructure, API,
program and inspection failures in place; never regenerate geometry to fix those failures.
For a geometry escalation state local_repair_status: available, exhausted, uncertain or not_applicable.
Use exhausted when this stage cannot establish a supported executable repair, including when the local
reconstruction hypotheses were ruled out. Cite the failed artifact and current diagnostic evidence. Do not
keep the target at this stage merely because you have not designed the upstream replacement yourself.
When upstream_recovery.required is true, global must select rollback to a responsible producer from the
advertised targets, optionally consulting that producer at an EARLIER stage to localize responsibility.
Do not resume the failed downstream stage with another diagnosis, rename the same route, or pause the case
just because local repair is unsupported. The upstream owner develops its own replacement/repair plan after
rollback; global needs failure evidence and a changed objective, NOT a complete executable upstream solver.
Select the nearest responsible boundary: pose/relation failures may return to candidates or approved repair;
unusable repaired geometry may return to solid/cleanup/TRELLIS; a 3D representation inconsistent with the
accepted image returns to TRELLIS, whereas a defective image or completion hypothesis returns to MM.
Do not blindly return every failure to MM. Accepted upstream data, failed revisions and original provenance
remain historical evidence; invalidated downstream approvals, regions, candidates and acceptance cannot be reused.
New diagnostic files, new method names and altered wording do not resolve an unchanged failing input. Only
an accepted stage result or changed upstream artifact starts a new recovery branch. A failed local rework
must not be followed by endless same-input local retries.
At the root MM boundary, supported local correction or justified targeted generation remains possible;
if neither is authorized or supported, report the explicit root-stage blocker. A same-stage generation
rollback is allowed only at MM/TRELLIS with remaining generation allowance and a changed evidence-led plan.
Rollback never resets request/token/time/generation usage. Exhausted generation allowance is shown explicitly;
CPU repair/reassessment can still be considered, but cannot masquerade as a new GPU generation. Request explicit
additional authorization if another generation is necessary. Preserve B/GT isolation and existing evidence forwarding.
This routing rule overrides older advice to keep proposing local alternatives before considering upstream rework.
'''


def enabled(state):
    return getattr(state, 'spec', {}).get('workflow_convergence_v1', {}).get('upstream_recovery') in (VERSION, LEGACY_VERSION)


def instructions(state):
    import workflow_bounded_recovery_v1 as bounded
    return INSTRUCTIONS if bounded.enabled(state) else LEGACY_INSTRUCTIONS


def input_key(state, stage):
    return object_hash(dict(stage=stage, upstream={name: None if not state.latest(name) else
        dict(id=state.latest(name)['id'], artifact_hash=state.latest(name).get('artifact_hash'))
        for name in STAGES[:STAGES.index(stage)]}))


def generation_allowance(state, stage):
    if stage not in ('mm', 'trellis'):
        return None
    allowed = state.spec.get('resource_limits', {}).get(stage + '_attempts')
    excluded = {'geometry_prior', 'reinspect', 'novel', 'known', 'import'}
    used = sum(row.get('stage') == stage and row.get('operation') not in excluded
        for row in state.data.get('attempts', []))
    used += state.spec.get('lineage_usage_v1', {}).get('generation_attempts', {}).get(stage, 0)
    authorized = state.spec.get('generation_authorized') is True
    return dict(authorized=authorized, used=used, allowed=allowed,
        remaining=max(0, allowed - used) if isinstance(allowed, int) else None,
        available=authorized and (allowed is None or used < allowed), usage_reset=False)


def geometric_rejection(attempt):
    if not attempt or attempt.get('status') not in ('rejected', 'invalidated') or not attempt.get('review'):
        return False
    receipt = attempt.get('receipt', {})
    if receipt.get('review_status') == 'accepted' or all(attempt['review'].get('verdicts', {}).values()) and receipt.get('hard_pass'):
        return False
    evidence = receipt.get('evidence', {})
    if evidence.get('error_type') or evidence.get('worker_exit_code') or receipt.get('checks', {}).get('worker_completed') is False:
        return False
    return receipt.get('hard_pass') is True or bool(receipt.get('checks'))


def failed_rework(state, stage):
    current = state.latest(stage)
    if not geometric_rejection(current):
        return []
    rows = [row for row in state.data.get('attempts', []) if row.get('stage') == stage
        and row.get('dependencies') == current.get('dependencies') and geometric_rejection(row)]
    distinct = {row.get('artifact_hash') for row in rows if row.get('artifact_hash')}
    return [row['id'] for row in rows] if len(distinct) > 1 else []


def targets(state, stage):
    result = [dict(stage=name, owner=OWNERS[name], artifact=state.latest(name)['id'],
        generation=generation_allowance(state, name), CPU_reassessment_requires_supported_plan=True)
        for name in STAGES[:STAGES.index(stage)] if state.latest(name)
        and state.latest(name).get('artifact_hash') and state.latest(name).get('status') == 'accepted']
    allowance = generation_allowance(state, stage)
    if allowance and allowance['available']:
        result.append(dict(stage=stage, owner=OWNERS[stage], generation=allowance,
            same_stage_targeted_generation=True, changed_plan_required=True))
    return result


def option(state):
    import workflow_bounded_recovery_v1 as bounded
    if bounded.enabled(state):
        return bounded.option(state)
    result = dict(required=False, targets=[], automatic_acceptance=False, usage_reset=False)
    if not enabled(state) or not hasattr(state, 'next_stage'):
        return result
    stage = state.next_stage()
    pending = state.data.get('pending') or {}
    if not stage or pending.get('kind') not in ('escalation', 'no_progress', 'diagnostic_progress_review'):
        return result
    if (pending.get('contract_failure') or pending.get('technical_failure')
            or pending.get('reason') == 'Local program repair route exhausted'):
        return result
    key = input_key(state, stage)
    previous = state.data.get('workflow', {}).get('producer_recovery', {}).get(key, {})
    attempts = failed_rework(state, stage)
    current = state.latest(stage) or {}
    receipt = current.get('receipt', {})
    technical = bool(receipt.get('evidence', {}).get('error_type')
        or receipt.get('evidence', {}).get('worker_exit_code')
        or receipt.get('checks', {}).get('worker_completed') is False)
    if technical and not geometric_rejection(current):
        return result
    explicit = pending.get('local_repair_status') == 'exhausted'
    earlier = pending.get('target_stage') in STAGES[:STAGES.index(stage)] and geometric_rejection(current)
    revisited = bool(previous.get('local_resumed') and not previous.get('resolved_by')
        and geometric_rejection(state.latest(stage)))
    required = bool(attempts or explicit or earlier or revisited or pending.get('upstream_recovery_required'))
    choices = targets(state, stage)
    result.update(required=required and bool(choices), source_stage=stage, input_key=key,
        failed_attempts=attempts, targets=choices, root_stage=stage == 'mm',
        local_branch_exhausted=required, current_generation=generation_allowance(state, stage))
    if required:
        result['next_action'] = ('Global rollback to the responsible advertised producer, not resume at the failed stage. '
            'Upstream owns the replacement plan; diagnosis success alone is not geometry progress.' if choices else
            'No earlier producer or authorized generation remains. Report the explicit root-stage blocker without resetting budgets.')
    return result


def filter_actions(state, role, names):
    import workflow_bounded_recovery_v1 as bounded
    if bounded.enabled(state):
        if bounded.terminal(state):
            return []
        recovery = bounded.option(state)
        if not recovery['targets']:
            return [name for name in names if name not in ('rollback', 'restore_version')]
        return names
    recovery = option(state)
    if role == 'global' and not state.data.get('consultation') and recovery['required']:
        blocked = {'resume_specialist', 'pause_task'}
        if recovery['source_stage'] == 'mm':
            blocked.add('consult_role')
        return [name for name in names if name not in blocked]
    return names


def before_action(state, role, action, arguments):
    import workflow_bounded_recovery_v1 as bounded
    if bounded.enabled(state):
        return bounded.before_action(state, role, action, arguments)
    if not enabled(state):
        return
    if action == 'escalate' and arguments.get('local_repair_status') == 'exhausted':
        import task_card
        task_card.references(arguments.get('evidence_ids', []), task_card.evidence(state), required=True)
    recovery = option(state)
    if role != 'global' or not recovery['required'] or state.data.get('consultation'):
        return
    if action in ('resume_specialist', 'pause_task'):
        raise ValueError('Local geometry recovery is exhausted for this input: select upstream rollback. '
            'A new diagnostic or route name cannot substitute for changing the responsible producer.')
    if action == 'rollback' and arguments.get('target') not in {row['stage'] for row in recovery['targets']}:
        raise ValueError('Rollback must cross the responsible producer boundary; same-stage rollback is only '
            'available for authorized targeted MM/TRELLIS generation with remaining allowance')
    if action == 'consult_role':
        target = arguments.get('target_stage')
        if target not in STAGES[:STAGES.index(recovery['source_stage'])] or OWNERS.get(target) != arguments.get('role'):
            raise ValueError('Consult the upstream owner at an earlier target_stage to identify responsibility, '
                'not the failed downstream stage for another local repair plan')


def after_action(state, role, action, arguments, result, before):
    import workflow_bounded_recovery_v1 as bounded
    if bounded.enabled(state):
        return bounded.after_action(state, role, action, arguments, result, before)
    if not enabled(state):
        return
    stage = state.next_stage()
    workflow = state.data.setdefault('workflow', {})
    records = workflow.setdefault('producer_recovery', {})
    if action == 'resume_specialist' and result.get('status') == 'specialist_resumed' and stage:
        current = state.latest(stage)
        if geometric_rejection(current):
            record = records.setdefault(input_key(state, stage), {})
            record.update(local_resumed=True, source_stage=stage)
            record.pop('resolved_by', None)
    if action == 'review_stage' and result.get('status') == 'accepted':
        key = input_key(state, arguments['stage'])
        if key in records:
            records[key]['resolved_by'] = state.latest(arguments['stage'])['id']
    if action == 'rollback' and result.get('status') == 'rolled_back':
        workflow.setdefault('producer_rollbacks', []).append(dict(source_stage=before.get('source_stage'),
            target=arguments['target'], prior_input_key=before.get('input_key'), current_stage=stage,
            current_source_hashes={name: (state.latest(name) or {}).get('artifact_hash')
                for name in STAGES[:STAGES.index(arguments['target'])]}, usage_reset=False))
        result['producer_recovery'] = dict(target=arguments['target'], generation=generation_allowance(state, arguments['target']),
            automatic_acceptance=False, usage_reset=False)
    if action == 'review_stage' and result.get('status') == 'rejected' and stage and not state.data.get('pending'):
        rejected = failed_rework(state, stage)
        if rejected and targets(state, stage):
            state.data['pending'] = dict(kind='escalation', source_role=OWNERS[stage], from_stage=stage,
                upstream_recovery_required=True, local_repair_status='exhausted',
                evidence_ids=rejected[-5:], reason='A local rework of the same upstream input was reviewed and rejected. '
                    'Global must choose the responsible producer boundary; current numeric evidence is not overridden.',
                suggested_action='Rollback upstream with the failure evidence and changed objective; the producer develops its own repair plan.')
            result.update(next_action='global_upstream_recovery', next_role='global')
    state.commit()
