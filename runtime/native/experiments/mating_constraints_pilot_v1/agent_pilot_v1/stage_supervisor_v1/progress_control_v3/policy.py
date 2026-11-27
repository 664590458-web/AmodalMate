import copy
import math

from paths import object_hash


def progress_contract(original):
    contract = copy.deepcopy(original)
    for key in ('max_total_attempts', 'max_diagnostics', 'max_rollbacks', 'max_wall_seconds',
                'max_model_requests', 'max_known_tokens'):
        contract[key] = None
    for stage in contract['stages']:
        stage['max_attempts'] = None
    contract['max_no_progress_reworks'] = 3
    contract['resource_policy'] = dict(version='progress_first_v3',
        authorization='User permits relaxed resources; prevent meaningless repetitions instead of stopping productive work at fixed totals.',
        soft_limits=dict(model_requests=20, known_tokens=160000, wall_seconds=3600,
                         total_attempts=12, diagnostics=4, rollbacks=2),
        max_stalled_actions=8, repeated_action_limit=3,
        comparable_evidence_metrics=dict(zero_area_faces='lower', boundary_edges='lower',
            nonmanifold_edges='lower', winding_inconsistent_edges='lower'),
        no_automatic_main_session_takeover=True, final_acceptance_unchanged=True)
    return contract


def enabled(contract):
    return contract.get('resource_policy', {}).get('version') == 'progress_first_v3'


def exceeded(count, limit):
    return limit is not None and count >= limit


def independent_progress(before, after, contract):
    previous_checks = before.get('checks', {})
    current_checks = after.get('checks', {})
    regressions = [key for key, value in previous_checks.items()
                   if value is True and current_checks.get(key) is not True]
    improvements = [key for key, value in previous_checks.items()
                    if value is False and current_checks.get(key) is True]
    for key in ('watertight', 'winding_consistent', 'is_volume'):
        previous = before.get('evidence', {}).get(key)
        current = after.get('evidence', {}).get(key)
        if previous is False and current is True:
            improvements.append('evidence.' + key)
        if previous is True and current is not True:
            regressions.append('evidence.' + key)
    for key, direction in contract.get('resource_policy', {}).get('comparable_evidence_metrics', {}).items():
        previous = before.get('evidence', {}).get(key)
        current = after.get('evidence', {}).get(key)
        if type(previous) not in (int, float) or type(current) not in (int, float):
            continue
        if not math.isfinite(previous) or not math.isfinite(current):
            continue
        change = previous - current if direction == 'lower' else current - previous
        tolerance = max(1e-9, abs(previous) * .01)
        if change > tolerance:
            improvements.append('evidence.' + key)
        if change < -tolerance:
            regressions.append('evidence.' + key)
    return dict(observed=bool(improvements and not regressions), improvements=improvements, regressions=regressions)


def evidence_scope(state):
    attempts = {row['id']: row for row in state['attempts']}
    current = {stage: dict(id=identifier, status=attempts[identifier]['status'],
                          artifact=object_hash(attempts[identifier].get('files', {})))
               for stage, identifier in state['current'].items() if identifier in attempts}
    diagnoses = [row.get('report_sha256') or row.get('signature')
                 for row in state['events'] if row.get('status') == 'completed']
    return object_hash(dict(current=current, diagnoses=diagnoses))


def action_identity(name, arguments, state):
    return object_hash([name, arguments, evidence_scope(state)])


def stalled_actions(tools):
    count = 0
    for tool in reversed(tools):
        if tool.get('meaningful_progress'):
            break
        count += 1
    return count
