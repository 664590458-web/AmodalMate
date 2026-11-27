import copy
import time

from common import object_hash


READS = {'retrieve_methods', 'read_method', 'read_diagnostic', 'inspect_provenance'}


def execute(controller, role, arguments, dispatch):
    state = controller.state
    if (role == 'global' or role != state.role() or state.data.get('consultation')
            or state.data['status'] != 'active' or state.data['pending']):
        raise PermissionError('Work packages require the active specialist without pending coordination')
    if set(arguments) != {'stage', 'operation', 'parameters'} or arguments['stage'] != state.next_stage():
        raise ValueError('Work package requires the current stage, operation and parameters only')
    parameters = arguments['parameters']
    if not isinstance(parameters, dict) or set(parameters) != {'steps'}:
        raise ValueError('Work package parameters require steps only')
    steps = parameters['steps']
    if not isinstance(steps, list) or not 2 <= len(steps) <= 3:
        raise ValueError('A work package contains two or three bounded steps')
    for step in steps:
        if not isinstance(step, dict) or set(step) != {'action', 'arguments'} or not isinstance(step['arguments'], dict):
            raise ValueError('Each step requires action and object arguments')
    names = [step['action'] for step in steps]
    read_only = all(name in READS for name in names)
    review_next = len(steps) == 2 and names[0] == 'review_stage' and (names[1] in READS or names[1] == 'execute_stage')
    if not read_only and not review_next:
        raise ValueError('Only read-only batches or review-then-next are supported; no execution followed by unseen review')
    if review_next and steps[0]['arguments'].get('stage') != state.next_stage():
        raise ValueError('Review the current stage only')
    if names[-1] == 'execute_stage':
        following = steps[-1]['arguments']
        if following.get('operation', 'default') != 'default' or any(key in following for key in ('code', 'method', 'reuse_diagnostics')):
            raise ValueError('Review-and-execute supports already specified default steps only; new code needs a fresh decision')
        if following.get('stage') == arguments['stage']:
            raise ValueError('Do not precommit a retry before reviewing new failure evidence')
    rows = state.data.setdefault('work_packages', [])
    record = dict(id='package_%03d' % len(rows), owner=role, stage=arguments['stage'],
        input_scope=state.scope(), request_hash=object_hash(arguments), status='running', steps=[], started_at=time.time())
    rows.append(record)
    state.commit()
    for step in steps:
        if state.data['status'] != 'active' or state.data['pending'] or state.role() != role:
            record.update(status='stopped', reason='A handoff, escalation, pause or role boundary requires a fresh decision')
            break
        row = dict(action=step['action'], arguments=copy.deepcopy(step['arguments']),
            before_scope=state.scope(), status='started')
        record['steps'].append(row)
        state.commit()
        try:
            result = dispatch(role, step['action'], copy.deepcopy(step['arguments']))
        except Exception as error:
            row.update(status='rejected', error_type=type(error).__name__, reason=str(error)[:1600])
            record.update(status='stopped', reason='Step rejected; completed steps are retained, never replayed automatically')
            break
        row.update(status='completed', result=result, after_scope=state.scope())
        state.commit()
        if state.data['status'] != 'active':
            record.update(status='stopped', reason='The original budget or safety policy paused this run')
            break
        if step['action'] == 'review_stage' and result.get('status') != 'accepted':
            record.update(status='stopped', reason='Review did not accept; diagnose the new failure before choosing another action')
            break
    if record['status'] == 'running':
        record['status'] = 'completed'
    record['finished_at'] = time.time()
    state.commit()
    return dict(status='work_package_' + record['status'], package_id=record['id'], steps=record['steps'],
        reason=record.get('reason'), new_evidence=any(row.get('result', {}).get('new_evidence') is True for row in record['steps']),
        new_information=any(row.get('result', {}).get('new_information') is True for row in record['steps']))
