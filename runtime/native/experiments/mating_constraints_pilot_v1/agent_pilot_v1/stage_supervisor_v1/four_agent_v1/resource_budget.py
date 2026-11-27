import time

from common import ROLES, read


def validate(limits):
    fields = {'model_requests', 'reported_tokens', 'elapsed_seconds', 'mm_attempts', 'trellis_attempts'}
    if not isinstance(limits, dict) or set(limits) != fields:
        raise ValueError('Explicit resource limits require all five supported fields')
    if any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError('Resource limits must be positive integers')
    return dict(limits)


def check(state, stage=None, now=None, operation=None):
    limits = state.spec.get('resource_limits')
    if limits is None:
        return None
    validate(limits)
    ledgers = []
    for role in ROLES:
        path = state.directory / 'agents' / role / 'api_ledger.json'
        if path.exists():
            ledgers.extend(read(path))
    transactions = state.data['transactions']
    started = transactions[0]['started_at'] if transactions else (time.time() if now is None else now)
    observed = dict(model_requests=len(ledgers),
        reported_tokens=sum((row.get('usage') or {}).get('total_tokens', 0) for row in ledgers),
        elapsed_seconds=max(0., (time.time() if now is None else now) - started))
    for key in ('model_requests', 'reported_tokens', 'elapsed_seconds'):
        if observed[key] >= limits[key]:
            return dict(limit=key, allowed=limits[key], observed=observed[key],
                unknown_usage=sum(not row.get('usage') for row in ledgers))
    excluded = {'geometry_prior'}
    if 'workflow_convergence_v1' in state.spec:
        excluded.update(('reinspect', 'novel', 'known', 'import'))
    if stage in ('mm', 'trellis') and operation not in excluded:
        count = sum(row['stage'] == stage and row.get('operation') not in excluded for row in state.data['attempts'])
        count += state.spec.get('lineage_usage_v1', {}).get('generation_attempts', {}).get(stage, 0)
        key = stage + '_attempts'
        if count >= limits[key]:
            return dict(limit=key, allowed=limits[key], observed=count)
    return None


def pause(state, evidence):
    state.data.update(status='paused_resource_budget',
        stop_reason='Frozen unattended-run resource limit reached: ' + evidence['limit'],
        resource_budget_stop=evidence)
    state.commit()
    return dict(status=state.data['status'], evidence=evidence, geometry_failure=False)
