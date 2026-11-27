import json
from pathlib import Path
import time


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def live(process):
    try:
        fields = Path('/proc/' + str(int(process['pid'])) + '/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] != 'Z' and fields[19] == str(process['ticks'])
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        return False


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def seconds(intervals):
    return sum(end - start for start, end in merge(intervals))


def clipped(intervals, sessions):
    return merge((max(start, lower), min(end, upper)) for start, end in intervals for lower, upper in sessions)


def account(run, now=None):
    now = time.time() if now is None else now
    clock = read(run / 'unattended/active_clock.json', None)
    if clock is None:
        state = read(run / 'state.json', None)
        if state is None or state.get('attempts') or state.get('transactions'):
            return dict(available=False)
        clock = dict(sessions=[], elapsed_seconds=0, active=None)
    windows = [[row['started_at'], row['finished_at']] for row in clock['sessions']]
    active_seconds = clock['elapsed_seconds']
    active = clock.get('active')
    uncertain = bool(active and not live(active.get('process')))
    if active and not uncertain:
        windows.append([active['started_at'], now])
        active_seconds += max(0, now - active['started_at'])
    calls = [row for path in (run / 'agents').glob('*/api_ledger.json') for row in read(path, [])]
    api = clipped([[row['started_at'], row.get('finished_at',
        now if active and not uncertain and row.get('status') == 'reserved' and row['started_at'] >= active['started_at'] else row['started_at'])]
        for row in calls], windows)
    worker_intervals, diagnostic_intervals, by_stage = [], [], {}
    for path in (run / 'unattended/workers').glob('*.json'):
        worker = read(path, {})
        if 'started_at' not in worker:
            continue
        end = worker.get('finished_at')
        if end is None:
            end = now if worker.get('state') == 'running' and live(worker.get('process')) else worker.get('updated_at', worker['started_at'])
        interval = [worker['started_at'], end]
        worker_intervals.append(interval)
        if worker.get('phase') == 'diagnostic':
            diagnostic_intervals.append(interval)
        by_stage.setdefault(worker.get('stage'), []).append(interval)
    workers = clipped(worker_intervals, windows)
    overlap = seconds(clipped(api, workers))
    api_seconds = seconds(api)
    compute_seconds = max(0, seconds(workers) - overlap)
    lineage = read(run / 'restart_lineage.json', {})
    previous = lineage.get('previous_usage', {}).get('cumulative_active_seconds', 0)
    span = max(end for _, end in windows) - min(start for start, _ in windows) if windows else 0
    return dict(available=True, active_seconds=round(active_seconds, 1),
        cumulative_active_seconds=round(active_seconds + previous, 1), previous_active_seconds=round(previous, 1),
        elapsed_span_seconds=round(span, 1), inactive_seconds=round(max(0, span - active_seconds), 1),
        api_seconds=round(api_seconds, 1), compute_seconds=round(compute_seconds, 1),
        diagnostic_seconds=round(seconds(clipped(diagnostic_intervals, windows)), 1),
        coordination_seconds=round(max(0, active_seconds - api_seconds - compute_seconds), 1),
        requests=len(calls), clock_incomplete=uncertain,
        stage_compute_seconds={stage: round(seconds(clipped(intervals, windows)), 1)
            for stage, intervals in by_stage.items() if stage})
