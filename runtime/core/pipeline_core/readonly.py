import copy

import technical_diagnostics_v1 as legacy

from .continuation import enabled as continuation_enabled, store as continuation_store
from . import readonly_policy
from .schema import OWNERS
from .storage import object_hash


COMPUTATIONS = {'diagnose', 'render_views', 'reinspect_stage'}
ALLOWED = {'diagnose', 'render_views', 'read_diagnostic', 'read_method', 'retrieve_methods',
    'read_context', 'inspect_provenance', 'escalate', 'review_stage'}


def enabled(state):
    return readonly_policy.enabled(state) or continuation_enabled(state)


def store(state):
    if readonly_policy.enabled(state):
        return state.data.setdefault('workflow', {}).setdefault(readonly_policy.POLICY, dict(diagnosis_groups=[]))
    return continuation_store(state)


def active(state, role):
    grant = store(state).get('grant') if enabled(state) else None
    return grant if grant and grant['owner'] == role else None


def prepare_resume(state, role, assessment, review_only=False):
    if review_only:
        from .scale_scope import active as scale_active
        if not scale_active(state) or role != 'global':
            raise PermissionError('Scope re-review is available only for bound global scale recovery')
    if not enabled(state) or not assessment or assessment['failure_kind'] == 'technical' or legacy.final_review_option(state)['available']:
        return legacy.prepare_resume(state, role, assessment)
    if role != 'global' or not state.data.get('pending'):
        raise PermissionError('Read-only geometry diagnosis requires current global coordination')
    from .recovery import ensure_issue
    issue = ensure_issue(state)
    stage = (state.data['pending'] or {}).get('from_stage') or state.next_stage()
    attempt = state.latest(stage)
    if not attempt or not attempt.get('artifact_hash'):
        raise ValueError('Read-only diagnosis needs a current bound artifact')
    groups = [row for row in store(state)['diagnosis_groups'] if row['issue'] == issue['id']]
    from .scale_scope import active as scale_active
    if not review_only and not scale_active(state) and len(groups) >= 2 and all(not row['new_information'] for row in groups[-2:]):
        raise ValueError('Two read-only groups added no measured information; decide responsibility or pause for evidence')
    result = dict(kind='geometry_readonly', owner=OWNERS[stage], stage=stage, issue=issue['id'],
        question=assessment['defect'], current_attempt=attempt['id'],
        source_artifact_hash=attempt['artifact_hash'], current=copy.deepcopy(state.data['current']),
        computations=[], prior_findings=signatures(state), new_information=False)
    if review_only:
        result['review_only'] = True
    return result


def signatures(state):
    from . import scale_scope
    if scale_scope.active(state):
        return scale_scope.decision_signatures(state)
    from . import solid_use
    if solid_use.active(state):
        return solid_use.decision_signatures(state)
    result = []
    for row in state.data.get('diagnostics', []):
        if row.get('status') == 'completed':
            findings = row.get('findings') or {}
            ignored = {'id', 'description', 'reason', 'timestamp', 'program_sha256'}
            if readonly_policy.enabled(state):
                from .diagnostic_evidence import metric_findings
                findings = metric_findings(state, row)
                ignored.update(('question', 'hypothesis', 'evidence_ids', 'code_sha256'))
            substantive = {key: value for key, value in findings.items()
                if key not in ignored}
            if substantive:
                result.append(object_hash(substantive))
    return sorted(set(result))


def filter_actions(state, role, names):
    grant = active(state, role)
    if grant:
        allowed = ALLOWED - COMPUTATIONS if grant.get('review_only') or len(grant['computations']) >= 3 else ALLOWED
        return [name for name in names if name in allowed]
    result = legacy.filter_actions(state, role, names)
    if continuation_enabled(state) and role == 'assembly' and legacy.active(state, role):
        from .checkpoint_recovery import option
        if option(state)['available'] and 'execute_stage' in names and 'execute_stage' not in result:
            result.append('execute_stage')
    return result


def guard(state, role, action, arguments):
    grant = active(state, role)
    if not grant:
        if continuation_enabled(state) and role == 'assembly' and action == 'execute_stage' and arguments.get('operation') == 'retry_export':
            from .checkpoint_recovery import option
            if not option(state)['available']:
                raise PermissionError('No complete bound checkpoint with a stopped worker is available')
            if arguments.get('stage') != 'assembly' or any(arguments.get(key) for key in ('parameters', 'code', 'reuse_diagnostics')):
                raise PermissionError('Checkpoint recovery cannot change geometry, code, poses or checks')
            return
        return legacy.guard(state, role, action, arguments)
    attempt = state.latest(grant['stage'])
    if (state.data['current'] != grant['current'] or not attempt
            or attempt.get('artifact_hash') != grant['source_artifact_hash']):
        raise ValueError('Read-only geometry authorization is stale')
    if action not in ALLOWED:
        raise PermissionError('Geometry evidence grant cannot edit, regenerate, change pose or acceptance')
    if action == 'review_stage' and arguments.get('stage') != grant['stage']:
        raise PermissionError('Re-review only this same authorized artifact')
    if action in COMPUTATIONS and (grant.get('review_only') or len(grant['computations']) >= 3):
        raise ValueError('Read-only group exhausted its three computations')


def reserve(state, role, action):
    grant = active(state, role)
    if grant and action in COMPUTATIONS:
        transactions = state.data.get('transactions', [])
        token = transactions[-1]['id'] if transactions else 'direct:' + str(len(grant['computations']))
        if any(row['transaction'] == token for row in grant['computations']):
            raise ValueError('Computation already reserved; reconcile its receipt, never repeat uncertain execution')
        grant['computations'].append(dict(transaction=token, action=action))
        state.commit()


def after_action(state, role, action, result):
    grant = active(state, role)
    if not grant:
        prior = legacy.active(state, role)
        if continuation_enabled(state) and prior and action == 'execute_stage' and result.get('status') == 'awaiting_review':
            attempt = state.latest('assembly')
            if attempt and attempt.get('export_retry_of') == prior['current_attempt']:
                state.data['workflow'].pop(legacy.KEY, None)
                result['next_action'] = 'Review fresh independent execution and validation; no automatic approval'
                return
        return legacy.after_action(state, role, action, result)
    grant['new_information'] = bool(set(signatures(state)) - set(grant['prior_findings']))
    if action == 'diagnose' and result.get('status') == 'completed':
        from .progress import reconcile
        from . import solid_use
        if not solid_use.active(state):
            reconcile(state)
    complete = action == 'escalate' or action == 'review_stage' or len(grant['computations']) >= 3
    if complete:
        if not grant.get('review_only'):
            store(state)['diagnosis_groups'].append(copy.deepcopy(grant))
        store(state).pop('grant', None)
        if action != 'review_stage' or result.get('status') != 'accepted':
            state.data['pending'] = dict(kind='escalation', from_stage=grant['stage'], source_role=role,
                reason='Read-only evidence group completed; global must decide the next supported action',
                local_repair_status='uncertain', bounded_issue=grant['issue'])
        result['read_only_group_complete'] = True
        state.commit()
