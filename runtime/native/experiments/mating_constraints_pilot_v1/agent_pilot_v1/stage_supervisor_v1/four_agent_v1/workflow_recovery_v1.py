import copy
import re

from common import object_hash
import task_card


PROGRAM_ERRORS = {'SyntaxError', 'NameError', 'TypeError', 'KeyError', 'AttributeError',
    'ModuleNotFoundError', 'ImportError', 'JSONDecodeError', 'WorkerExecutionError',
    'AcceptanceExecutionTimeout', 'ExecutionResourceFailure'}
PROGRAM_MARKERS = ('preflight', 'measure', 'schema', 'sandbox', 'frame invariant', 'acceptance execution')
CONTROLLER_ERRORS = (TypeError, AttributeError, KeyError, NameError, AssertionError)


def contract_rejection(state, role, error, action=None):
    from workflow_actions_v1 import available
    return dict(status='rejected_before_tool', category='action_contract', error_type=type(error).__name__,
        reason=str(error)[:2200], owner=role, action=getattr(error, 'action', action or 'malformed_decision'),
        field=getattr(error, 'path', None), expected_contract=getattr(error, 'expected', None),
        available_actions=available(state, role), tool_executed=False, new_evidence=False,
        next_action='Correct the named fields using the advertised schema and resubmit the current action. '
            'Do not regenerate, modify geometry, or ask a specialist to edit controller code.')


def record_contract_failure(state, role, result, maximum):
    if result.get('category') != 'action_contract' or state.data['status'] != 'active':
        return
    workflow = state.data.setdefault('workflow', {})
    identity = object_hash([role, state.scope(), result['action'], result.get('field') or result.get('error_type'),
        result.get('expected_contract')])
    record = workflow.setdefault('contract_failures', {}).setdefault(identity,
        dict(owner=role, action=result['action'], count=0, scope=state.scope(), escalated=False))
    record['count'] += 1
    workflow['contract_feedback'] = dict(result, scope=state.scope(), count=record['count'])
    if record['count'] > maximum:
        if role == 'global' or record['escalated']:
            state.data.update(status='paused_action_contract', stop_reason='Action contract remains invalid after bounded correction')
        else:
            record['escalated'] = True
            state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=state.next_stage(),
                reason='Action parameter corrections exhausted; geometry is unchanged',
                suggested_action='Resume the same specialist with the explicit field correction, not approval or host-code editing',
                contract_failure=identity)
    state.commit()


def controller_failure(state, error):
    result = dict(status='execution_failed', category='controller_infrastructure', scope='batch', retryable=False,
        error_type=type(error).__name__, reason=str(error)[:2200], geometry_verdict='not_established',
        next_action='Repair and validate the controller outside this frozen run. Preserve artifacts and budgets; '
            'do not delegate host-code repair to geometry agents or regenerate inputs.')
    state.data.update(status='paused_workflow_infrastructure', stop_reason=result['reason'], execution_failure=result)
    state.commit()
    return result


def program_failure(state, result):
    if result.get('category') in ('action_contract', 'controller_infrastructure'):
        return None
    if result.get('status', '').startswith('work_bundle_'):
        for step in reversed(result.get('steps', [])):
            failure = program_failure(state, step.get('result', step))
            if failure:
                return failure
    if result.get('status') == 'failed' and ('findings' in result or result.get('category') == 'program_error'):
        findings = result.get('findings', result)
        return findings.get('error_type', 'DiagnosticExecutionError'), findings.get('reason', findings.get('error', str(findings)))
    if (result.get('error_type') in PROGRAM_ERRORS or result.get('error_type') == 'ValueError'
            and any(word in result.get('reason', '').lower() for word in PROGRAM_MARKERS)):
        return result['error_type'], result.get('reason', '')
    attempt = next((row for row in state.data.get('attempts', []) if row['id'] == result.get('attempt')), None)
    if not attempt:
        return None
    evidence = attempt.get('receipt', {}).get('evidence', {})
    kind = evidence.get('error_type')
    reason = evidence.get('error', evidence.get('reason', ''))
    if kind in PROGRAM_ERRORS or kind == 'ValueError' and any(word in reason.lower() for word in PROGRAM_MARKERS):
        return kind, reason
    return None


def record_failure(state, role, action, arguments, result, maximum):
    from workflow_resources_v1 import record_failure as resource_failure
    if resource_failure(state, result):
        return
    failure = program_failure(state, result)
    if not failure or state.data['status'] != 'active':
        if result.get('status') in ('completed', 'accepted') and not result.get('cached'):
            state.data.setdefault('workflow', {}).pop('last_technical_failure', None)
        return
    stage = arguments.get('stage') or state.next_stage()
    upstream = {row['stage']: row.get('artifact_hash') for row in state.data['attempts']
        if row['stage'] != stage and row['status'] == 'accepted'
        and state.data['current'].get(row['stage']) == row['id']}
    workflow = state.data.setdefault('workflow', {})
    reason = re.sub(r'\b\d+(?:\.\d+)?\b', '<n>', failure[1])
    reason = re.sub(r'/(?:[^\s:]+/)*[^\s:]+', '<path>', reason)
    identity = object_hash([role, stage, upstream, failure[0], reason[:400], workflow.get('route', 'initial')])
    record = workflow.setdefault('program_failures', {}).setdefault(identity,
        dict(owner=role, stage=stage, count=0, error_type=failure[0], reason=failure[1][:1200], input_binding=upstream))
    record['count'] += 1
    workflow['last_technical_failure'] = dict(record, geometry_verdict='not_established')
    if record['count'] > maximum:
        workflow['route_guard'] = dict(record, identity=identity, exhausted=True,
            instruction='Repeated identical program failures exhausted local corrections. Select a distinct supported route; do not regenerate usable geometry to fix code.')
        state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=stage,
            reason='Local program repair route exhausted', suggested_action='Select a distinct evidence-supported route')
    state.commit()


def resume_plan(state, proposal):
    if __import__('workflow_bounded_recovery_v1').terminal(state):
        raise PermissionError('Final unsuccessful case cannot enqueue automatic continuation')
    if not isinstance(proposal, dict) or set(proposal) != {'route', 'question', 'evidence_ids'}:
        raise ValueError('A deferred plan requires route, question and current evidence_ids')
    if any(not isinstance(proposal[key], str) or len(proposal[key].strip()) < minimum
            for key, minimum in (('route', 4), ('question', 20))):
        raise ValueError('Describe a concrete different supported route and next question')
    task_card.references(proposal['evidence_ids'], task_card.evidence(state), required=True)
    workflow = state.data.setdefault('workflow', {})
    if proposal['route'] in workflow.get('used_deferred_routes', []):
        raise ValueError('An unchanged deferred route cannot repeatedly restart the case')
    if (state.data.get('pending') or {}).get('kind') in ('handoff', 'region'):
        raise PermissionError('A deferred plan cannot bypass a pending artifact/region approval')
    return dict(proposal, input_scope=state.scope(), owner='global', pending=copy.deepcopy(state.data.get('pending')))


def defer(state, reason, plan=None):
    if __import__('workflow_bounded_recovery_v1').terminal(state):
        raise PermissionError('Final unsuccessful case cannot be deferred for another attempt')
    if any(row.get('status') in ('reserved', 'started', 'uncertain') for row in state.data['transactions']):
        raise ValueError('Yield only at a committed action boundary')
    workflow = state.data.setdefault('workflow', {})
    workflow.update(deferred_reason=reason, cursor=dict(current=dict(state.data['current']), scope=state.scope()))
    if plan:
        workflow['queued_strategy'] = plan
    state.data.update(status='paused_workflow_slice', stop_reason=reason)
    state.commit()


def resume(state):
    if __import__('workflow_bounded_recovery_v1').terminal(state):
        return False
    if state.data['status'] != 'paused_workflow_slice':
        return False
    workflow = state.data['workflow']
    cursor = workflow['cursor']
    if cursor != dict(current=dict(state.data['current']), scope=state.scope()):
        raise ValueError('Deferred geometry/evidence changed; do not silently rebind the checkpoint')
    if any(row.get('status') in ('reserved', 'started', 'uncertain') for row in state.data['transactions']):
        raise ValueError('Deferred state contains an unresolved transaction')
    plan = workflow.get('queued_strategy')
    if plan:
        task_card.references(plan['evidence_ids'], task_card.evidence(state), required=True)
        if plan['input_scope'] != state.scope():
            raise ValueError('Deferred strategy evidence became stale')
        if plan.get('owner', 'global') != 'global':
            raise PermissionError('Deferred alternatives must return to global for an authorized routing decision')
        workflow.pop('queued_strategy')
        workflow.setdefault('used_deferred_routes', []).append(plan['route'])
        workflow['route'] = plan['route']
        pending = copy.deepcopy(plan.get('pending')) or dict(kind='escalation', from_stage=state.next_stage(),
            reason='Reassess the supported deferred route before specialist execution')
        state.data.update(pending=pending, directive=plan['question'])
    state.data.update(status='active', stop_reason=None)
    state.commit()
    return True
