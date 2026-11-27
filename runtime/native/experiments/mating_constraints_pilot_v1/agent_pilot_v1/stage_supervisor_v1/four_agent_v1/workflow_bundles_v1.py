import copy
import time

from common import object_hash, read, verify
import workflow_actions_v1 as actions


def steps(controller, role, arguments):
    template = arguments['template']
    refs = arguments.get('method_refs', [])
    if len(refs) > 3:
        raise ValueError('A mechanical bundle reads at most three explicitly selected methods')
    result = [('read_method', dict(ref=reference)) for reference in refs]
    if template == 'prepare_stage':
        if set(arguments) - {'template', 'method_refs'}:
            raise ValueError('Stage preparation accepts only explicit method references')
        return result
    if template == 'inspect_pair':
        if role != 'assembly' or set(arguments) - {'template', 'method_refs', 'diagnosis'}:
            raise PermissionError('Pair inspection is an assembly-owned read-only bundle')
        result.append(('inspect_B', {}))
        result.append(('diagnose', arguments.get('diagnosis', dict(bundle='assembly_health_v1'))))
    elif template == 'register_and_execute':
        if (role != 'assembly' or controller.state.next_stage() != 'assembly'
                or set(arguments) - {'template', 'method_refs', 'registration', 'execution'}):
            raise PermissionError('Acceptance registration/execution requires current assembly')
        registration, execution = arguments.get('registration'), arguments.get('execution')
        if not isinstance(registration, dict) or not isinstance(execution, dict):
            raise ValueError('Supply the complete registration and already specified pose proposal')
        if (registration.get('stage') != 'assembly' or registration.get('operation') != 'register_acceptance'
                or execution.get('stage') != 'assembly' or execution.get('operation') not in ('novel', 'default')):
            raise ValueError('Registration plus one assembly proposal only; no review or geometry edit')
        result.extend([('execute_stage', registration), ('execute_stage', execution)])
    elif template == 'approved_repair':
        if role != 'assembly' or controller.state.next_stage() != 'repair' or set(arguments) - {'template', 'method_refs'}:
            raise PermissionError('Approved repair accepts no code/parameter overrides')
        result.append(('execute_stage', dict(stage='repair', operation='approved')))
    else:
        raise ValueError('Unknown fixed work bundle')
    return result


def execute(controller, role, arguments):
    state = controller.state
    if (state.role() != role or role == 'global' or state.data['status'] != 'active'
            or state.data.get('pending') or state.data.get('consultation')):
        raise PermissionError('Mechanical bundles require an active specialist without pending review')
    scheduled = steps(controller, role, arguments)
    for action, fields in scheduled:
        actions.validate(state, role, action, fields)
    if arguments['template'] == 'prepare_stage':
        inputs = read(state.directory / 'inputs.json')
        verify(state.directory / 'input_A', inputs['A'])
        from interface_access import b_available
        if b_available(state, role):
            verify(state.directory / 'input_B', inputs['B'])
    rows = state.data.setdefault('workflow', {}).setdefault('bundles', [])
    record = dict(id='bundle_%03d' % len(rows), owner=role, template=arguments['template'],
        input_scope=state.scope(), request_hash=object_hash(arguments), status='running', steps=[], started_at=time.time())
    rows.append(record)
    state.commit()
    for action, fields in scheduled:
        if state.data['status'] != 'active' or state.data.get('pending') or state.role() != role:
            record.update(status='stopped', reason='A new decision/role boundary requires the agent')
            break
        row = dict(action=action, arguments_hash=object_hash(fields), status='started')
        record['steps'].append(row)
        state.commit()
        try:
            result = controller.execute(role, action, copy.deepcopy(fields))
            row.update(status='completed', result=result)
        except Exception as error:
            from unattended_policy_v1 import classify
            from workflow_recovery_v1 import CONTROLLER_ERRORS
            if classify(error)['scope'] == 'batch' or any(
                    attempt.get('status') in ('reserved', 'running') for attempt in state.data['attempts']):
                raise
            row.update(status='failed', error_type=type(error).__name__, reason=str(error)[:1600])
            record.update(status='stopped', reason='Partial completed steps are retained; never replay them blindly')
            if isinstance(error, CONTROLLER_ERRORS):
                state.commit()
                raise
            break
        state.commit()
        if result.get('status') in ('rejected', 'rejected_by_controller', 'failed', 'not_applicable') or result.get('hard_pass') is False:
            record.update(status='stopped', reason='Inspect the returned failure before selecting another step')
            break
    if record['status'] == 'running':
        record['status'] = 'completed'
    record['finished_at'] = time.time()
    state.commit()
    return dict(status='work_bundle_' + record['status'], bundle_id=record['id'], steps=record['steps'],
        reason=record.get('reason'), new_evidence=any(row.get('result', {}).get('new_evidence') for row in record['steps']))
