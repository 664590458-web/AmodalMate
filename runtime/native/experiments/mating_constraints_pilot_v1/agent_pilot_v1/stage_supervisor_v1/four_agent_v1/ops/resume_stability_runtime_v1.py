from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import copy
from datetime import datetime
import fcntl
import math
import time

from common import read, save
from resource_budget import check
from stability_runtime_v1 import ResidentController, authorize_recovery, overlay_path


def resume(directory, authorization, send=False):
    with (directory / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = authorize_recovery(directory, authorization)
        controller = ResidentController(directory)
        state = controller.state
        batch = Path(state.spec['serial_resident_v1']['batch'])
        old_result = read(batch / (directory.name + '_result.json'))
        stopped = datetime.fromisoformat(old_result['finished_at']).timestamp()
        budget_error = check(state, now=stopped)
        started = state.data['transactions'][0]['started_at']
        remaining = state.spec['resource_limits']['elapsed_seconds'] - (stopped - started)
        if budget_error or remaining <= 0:
            raise ValueError('Original budget exhausted; recovery cannot reset counters or limits')
        option = controller.backend.reinspection_option('solid')
        status = dict(eligible=True, run=str(directory), remaining_seconds=remaining,
            solid_reinspection=option, generation_replay=False, started=False)
        if not send:
            save(overlay_path(directory).parent / 'readiness.json', status)
            return status
        recovery = overlay_path(directory).parent
        if (recovery / 'time_accounting.json').exists():
            raise ValueError('Recovery already attempted; reconcile before continuing')
        activated = time.time()
        limits = copy.deepcopy(state.spec['resource_limits'])
        state.spec['resource_limits']['elapsed_seconds'] = math.ceil(activated - started + remaining)
        save(recovery / 'time_accounting.json', dict(original_limits=limits, effective_limits=state.spec['resource_limits'],
            resumed_at=activated, remaining_seconds=remaining, downtime_excluded=True, requests_and_tokens_not_reset=True))
        save(recovery / 'result_before.json', old_result)
        state.data.update(status='active', stop_reason=None)
        state.data['directive'] += ('\nUser authorized correction of the execution infrastructure. Current-run diagnosis now '
            'uses the repaired worker; CPU Boolean dependencies pass a cold-process probe. Preserve existing MM/TRELLIS '
            'outputs and old rejection records. Global should resolve the current escalation normally. For interrupted '
            'solid validation, consult the available preserved-output reinspection before considering any geometry work. '
            'MM should independently measure visible evidence and design its own geometry proposal. No automatic approval.')
        state.data.setdefault('events', []).append(dict(kind='stability_runtime_recovery', at=activated,
            authorization=record['user_authorization'], overlay=str(overlay_path(directory))))
        state.commit()
        progress = read(batch / 'progress.json')
        progress.update(status='running', current=directory.name, reason='已授权的执行环境恢复；复用现有生成结果。')
        save(batch / 'progress.json', progress)
        try:
            controller.live()
        finally:
            current = read(directory / 'state.json')
            summary = dict(run_name=directory.name, status=current['status'], stop_reason=current.get('stop_reason'),
                current=current['current'], pending=current.get('pending'),
                finished_at=datetime.now().astimezone().isoformat(),
                seconds=old_result['seconds'] + time.time() - activated, recovery_seconds=time.time() - activated,
                recovery='stability_runtime_v1', original_result=str(recovery / 'result_before.json'))
            save(recovery / 'result.json', summary)
            save(batch / (directory.name + '_result.json'), summary)
            progress = read(batch / 'progress.json')
            progress['cases'] = [summary if row['run_name'] == directory.name else row for row in progress['cases']]
            progress.update(status='finished', current=None, reason='本次恢复尝试结束；各例结果如实保留，模型继续常驻。')
            from continue_stability_pending_v1 import publish
            publish(batch, read(batch / 'plan.json'), progress)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args(argv)
    directory = (ROOT / 'runs' / args.run_name).resolve()
    if directory.parent != ROOT / 'runs':
        parser.error('A project-local run name is required')
    print(resume(directory, args.authorization, args.send), flush=True)


if __name__ == '__main__':
    main()
