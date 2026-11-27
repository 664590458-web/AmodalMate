from pathlib import Path

from .schema import ROLES
from .storage import read


POLICY = 'case_operator_policy_v1'


class OperatorPause(Exception):
    pass


def binding(batch):
    return dict(version=1, batch=str(Path(batch).resolve()), reported_tokens=7_000_000,
        model_requests=150, pause_boundary='committed_action', unknown_usage='reported_lower_bound')


def configuration(state):
    config = state.spec.get(POLICY)
    if config is None:
        return None
    batch = Path(config['batch'])
    if config != binding(batch) or batch.parent != state.directory.parent.parent / 'batches':
        raise ValueError('Invalid case operator policy binding')
    plan = read(batch / 'plan.json')
    if state.directory.name not in [row['run_name'] for row in plan['cases']]:
        raise ValueError('Operator policy belongs to another batch')
    return config


def usage(directory):
    rows = []
    for role in ROLES:
        path = Path(directory) / 'agents' / role / 'api_ledger.json'
        if path.exists():
            rows.extend(read(path))
    values = [(row.get('usage') or {}).get('total_tokens') for row in rows]
    known = [value for value in values if type(value) is int and value >= 0]
    return dict(model_requests=len(rows), reported_tokens=sum(known),
        unknown_usage_requests=len(values) - len(known),
        total_tokens=sum(known) if len(known) == len(values) else None)


def limit(state):
    config = configuration(state)
    if config is None:
        return None
    measured = usage(state.directory)
    for key in ('model_requests', 'reported_tokens'):
        if measured[key] >= config[key]:
            return dict(limit=key, allowed=config[key], observed=measured[key], usage=measured,
                policy=POLICY, geometry_failure=False)
    return None


def pause_requested(state):
    config = configuration(state)
    if config is None:
        return False
    path = Path(config['batch']) / 'queue_pause.json'
    return path.exists() and read(path).get('paused') is True


def request_guard(state, legacy):
    if pause_requested(state):
        raise OperatorPause('Operator pause before the next network request')
    return limit(state) or legacy(state)


def pause(state):
    state.data.update(status='paused_operator', stop_reason='Operator pause at a committed action boundary')
    state.commit()


def stop_budget(state, evidence):
    state.data.update(status='paused_case_budget', stop_reason='Case budget reached: ' + evidence['limit'],
        case_budget_stop=evidence)
    state.commit()


def resume(state):
    if state.data['status'] == 'paused_operator' and configuration(state) and not pause_requested(state):
        state.data.update(status='active', stop_reason=None)
        state.commit()


def boundary(state):
    evidence = limit(state)
    if evidence:
        stop_budget(state, evidence)
        return True
    if pause_requested(state):
        pause(state)
        return True
    return False
