import json


def parse_decision(response, role, allowed):
    calls = [row for row in response.get('output', []) if row.get('type') == 'function_call']
    if len(calls) != 1 or calls[0].get('name') != 'act_' + role:
        raise ValueError('Expected one role-scoped executable decision')
    decision = json.loads(calls[0]['arguments'])
    if not isinstance(decision, dict) or decision.get('action') not in allowed:
        raise ValueError('Expected an allowed role action')
    arguments = json.loads(decision['arguments_json'])
    if not isinstance(arguments, dict):
        raise ValueError('Action arguments must be an object')
    return decision['action'], arguments


def rejection(error):
    return dict(status='rejected_before_tool', error_type=type(error).__name__,
        reason=str(error)[:1400], tool_executed=False, new_evidence=False,
        next_action='Resubmit one role-scoped action with valid JSON arguments_json; escape embedded code as JSON. No tool or geometry action ran. Do not assume partial execution or change the geometry plan solely to fix JSON syntax.')
