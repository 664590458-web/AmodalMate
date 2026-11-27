import time

from .schema import STAGES
from .timing import read, seconds


def decision_stage(state):
    pending = state.data.get('pending') or {}
    if pending.get('stage') in STAGES:
        return pending['stage']
    attempt = next((row for row in state.data.get('attempts', [])
                    if row['id'] == pending.get('attempt')), None)
    if attempt:
        return attempt['stage']
    return state.next_stage() or 'assembly'


def request_attribution(state):
    transactions = state.data.get('transactions', [])
    transaction = transactions[-1] if transactions else {}
    return dict(stage=transaction.get('stage', decision_stage(state)),
                transaction=transaction.get('id'), role=transaction.get('role'),
                basis='stage_at_decision_dispatch')


def usage(rows):
    result = dict(requests=len(rows), unknown_usage_requests=0, pending_requests=0)
    for field in ('input_tokens', 'output_tokens', 'total_tokens'):
        values = [(row.get('usage') or {}).get(field) for row in rows]
        valid = [value for value in values if type(value) is int and value >= 0]
        result['reported_' + field] = sum(valid)
        result[field] = sum(valid) if len(valid) == len(values) else None
    result['reported_cached_input_tokens'] = sum(
        (row.get('usage') or {}).get('input_tokens_details', {}).get('cached_tokens', 0) for row in rows)
    result['unknown_usage_requests'] = sum(
        type((row.get('usage') or {}).get('total_tokens')) is not int for row in rows)
    result['pending_requests'] = sum(row.get('status') == 'reserved' for row in rows)
    return result


def measure(run, now=None, running=False):
    now = time.time() if now is None else now
    state = read(run / 'state.json', {})
    calls = [dict(row, role=path.parent.name) for path in sorted((run / 'agents').glob('*/api_ledger.json'))
             for row in read(path, [])]
    transactions = state.get('transactions', [])
    worker_rows = [read(path, {}) for path in (run / 'unattended/workers').glob('*.json')]
    stages = []
    for stage in (*STAGES, 'unattributed'):
        stage_calls = [row for row in calls if row.get('attribution', {}).get('stage', 'unattributed') == stage]
        selected = [row for row in transactions if row.get('stage', 'unattributed') == stage]
        attempts = [row for row in state.get('attempts', []) if row.get('stage') == stage]
        intervals = [[row['started_at'], row.get('finished_at', now if running else row['started_at'])]
                     for row in selected if 'started_at' in row]
        workers = [row for row in worker_rows if row.get('stage') == stage and 'started_at' in row]
        status = attempts[-1].get('status') if attempts else 'not_started'
        if stage == 'repair' and not attempts and (state.get('current', {}).get('assembly') or state.get('status') == 'complete'):
            status = 'not_used'
        if running and selected and selected[-1].get('status') in ('reserved', 'started', 'decided', 'executing'):
            status = 'running'
        stages.append(dict(stage=stage, status=status, attempts=len(attempts),
            wall_seconds=round(seconds(intervals), 2),
            incomplete_timing=any('finished_at' not in row for row in selected) and not running,
            api_seconds=round(seconds([[row['started_at'], row.get('finished_at', now if running else row['started_at'])]
                                       for row in stage_calls]), 2),
            tool_seconds=round(seconds([[row['started_at'], row.get('finished_at', now if running else row.get('updated_at', row['started_at']))]
                                        for row in workers]), 2), usage=usage(stage_calls)))
    return dict(status=state.get('status', 'preparing'), stop_reason=state.get('stop_reason'),
                stages=stages, usage=usage(calls), updated_at=now,
                attribution='Decision start stage; global handoff charged to reviewed stage; retries retained',
                timing='Union of transaction intervals per stage; API/tool times are subsets, not additive')
