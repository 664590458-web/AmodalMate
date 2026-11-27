import fcntl
from pathlib import Path
import shutil
import time
from common import HERE, ROLES, digest, object_hash, read, save
import active_time_v1 as activity
from pipeline_core import queue_base as previous
from unattended_execution_v1 import AdoptedProcess, same_process, terminate_owned
import workflow_policy_v1 as policy
TERMINAL = {'complete', 'unresolved', 'execution_failed', 'cancelled'}

def outcome(directory):
    directory = Path(directory)
    path = directory / 'state.json'
    if path.exists():
        state = read(path)
        if state['status'] == 'paused_case_budget':
            return dict(status='unresolved', completion=False, controller_status=state['status'],
                category='case_budget', scope='case', retryable=False, geometry_verdict='not_established',
                reason=state.get('stop_reason'), budget=state.get('case_budget_stop'), current=state.get('current'))
        if state['status'] == 'paused_operator':
            return dict(status='deferred', completion=False, controller_status=state['status'],
                category='operator_pause', scope='case', retryable=True, geometry_verdict='not_established',
                reason=state.get('stop_reason'), current=state.get('current'))
        fault = state.get('engineering_fault') or {}
        if state['status'] == 'paused_engineering_fault' and fault.get('category') == 'workload_exceeded':
            return dict(status='execution_failed', completion=False, controller_status=state['status'],
                category='workload_exceeded', scope='case', retryable=False, geometry_verdict='not_established',
                reason='Solid extraction workload exceeds supported capacity; no automatic replay or geometric rejection',
                technical_failure=fault, current=state.get('current'))
        final = state.get('workflow', {}).get('bounded_recovery_v1', {}).get('outcome', {})
        if final.get('terminal') and (not any((row.get('status') in ('reserved', 'started', 'uncertain') for row in state.get('transactions', [])))):
            return dict(status='unresolved', completion=False, controller_status=state['status'], category='unresolved_geometry', scope='case', retryable=False, geometry_verdict='not_established', reason=final['reason'], current=state['current'], recovery_outcome=final)
        if state['status'] == 'paused_workflow_infrastructure':
            return dict(state['execution_failure'], completion=False, controller_status=state['status'], current=state['current'])
        if state['status'] == 'paused_action_contract':
            return dict(status='unresolved', completion=False, controller_status=state['status'], category='action_contract', scope='case', retryable=False, geometry_verdict='not_established', reason=state.get('stop_reason'), current=state['current'])
        fault = state.get('workflow', {}).get('last_technical_failure')
        if state['status'] in ('paused_needs_evidence', 'paused_no_progress') and fault:
            return dict(status='unresolved', completion=False, controller_status=state['status'], category='technical_recovery_unresolved', scope='case', retryable=False, geometry_verdict='not_established', reason=state.get('stop_reason'), technical_failure=fault, current=state['current'])
        if (state['status'] in ('paused_needs_evidence', 'paused_no_progress', 'paused_resource_budget')
                and not state.get('engineering_fault')
                and not any(row.get('status') in ('reserved', 'started', 'uncertain')
                    for row in state.get('transactions', []))):
            return dict(status='unresolved', completion=False, controller_status=state['status'],
                category='case_pause', scope='case', retryable=False, geometry_verdict='not_established',
                reason=state.get('stop_reason'), current=state.get('current'))
        if state['status'] == 'paused_workflow_slice':
            if any((row.get('status') in ('reserved', 'started', 'uncertain') for row in state['transactions'])):
                return dict(status='execution_failed', completion=False, category='uncertain_execution', scope='case', retryable=False, geometry_verdict='not_established')
            return dict(status='deferred', completion=False, controller_status=state['status'], category='cooperative_slice', retryable=True, scope='case', geometry_verdict='not_established', reason=state.get('stop_reason'), current=state['current'])
        delivery_path = directory / 'workflow/delivery.json'
        if state['status'] == 'complete' and delivery_path.exists() and (read(delivery_path)['status'] != 'complete'):
            return dict(status='delivery_pending', completion=False, controller_status='complete', category='delivery_incomplete', retryable=True, scope='case', geometry_verdict='accepted_delivery_pending', reason=read(delivery_path).get('reason'))
        journal_path = directory / 'unattended/decision.json'
        records = state.get('workflow', {}).get('bundles', [])
        if journal_path.exists() and records:
            (journal, record) = (read(journal_path), records[-1])
            if journal.get('phase') == 'executing' and journal.get('action') == 'work_bundle' and (journal.get('spec_sha256') == digest(directory / 'spec.json')) and (journal.get('release_sha256') == digest(directory / 'release.json')) and (record['request_hash'] == object_hash(journal.get('arguments'))) and (record['status'] in ('completed', 'stopped', 'running')) and (not any((step['status'] == 'started' for step in record['steps']))):
                return dict(status='execution_failed', completion=False, controller_status=state['status'], category='checkpoint_recovery', retryable=True, scope='case', geometry_verdict='not_established')
    result = previous.outcome(directory)
    if path.exists() and (directory / 'spec.json').exists():
        from .technical_continuation import classify_result
        result = classify_result(directory, state, result)
    return result

def run_statistics(directory):
    if not (directory / 'state.json').exists():
        return {}
    state = read(directory / 'state.json')
    calls = [call for role in ROLES if (directory / 'agents' / role / 'api_ledger.json').exists() for call in read(directory / 'agents' / role / 'api_ledger.json')]
    excluded = {'geometry_prior', 'reinspect', 'novel', 'known', 'import'}
    result = dict(model_requests=len(calls), reported_tokens=sum(((call.get('usage') or {}).get('total_tokens', 0) for call in calls)), unknown_usage=sum((not call.get('usage') for call in calls)), generation_attempts={stage: sum((attempt['stage'] == stage and attempt.get('operation') not in excluded for attempt in state.get('attempts', []))) for stage in ('mm', 'trellis')} if 'attempts' in state else None)
    baseline = read(directory / 'spec.json').get('lineage_usage_v1', {}).get('generation_attempts', {})
    if result['generation_attempts'] is not None:
        for (stage, count) in baseline.items():
            result['generation_attempts'][stage] += count
    try:
        result['cumulative_active_seconds'] = activity.elapsed(directory)
    except (OSError, ValueError, KeyError) as error:
        result['cumulative_active_seconds'] = None
        result['clock_issue'] = str(error)[:300]
    return result

def publish(batch):
    batch = Path(batch)
    queue = read(batch / 'queue.json')
    rows = queue['cases']
    progress = dict(status=queue['status'], current=queue.get('current'), updated_at=time.time(), complete=sum((row['status'] == 'complete' for row in rows)), processed=sum((row['status'] in TERMINAL for row in rows)), total=len(rows), difficult_pending=sum((row['status'] == 'deferred' for row in rows)), automatic_resumes=sum((row.get('resumes', 0) for row in rows)), manual_interventions=None, cases=[dict(run_name=row['run_name'], **dict(row.get('result', {}), status=row['status'], seconds=sum((item.get('seconds', 0) for item in row.get('attempt_results', [])))), usage=run_statistics(HERE / 'runs' / row['run_name']), cumulative_process_seconds=sum((item.get('seconds', 0) for item in row.get('attempt_results', []))), visits=row.get('launches', 0)) for row in rows])
    delivery = batch / 'gallery_delivery.json'
    if delivery.exists():
        progress['report_delivery'] = read(delivery)['status']
    save(batch / 'progress.json', progress)
    lines = ['# v1 自动接续批量报告', '', '状态：' + queue['status'], '', '装配与交付完成 %d / %d；处理结束、时间片结束均不等于装配成功。' % (progress['complete'], len(rows)), '', '| 样本 | 状态 | 累计进程分钟 | 请求数 | 启动次数 | 原因 |', '| --- | --- | ---: | ---: | ---: | --- |']
    for row in progress['cases']:
        lines.append('| %s | %s | %.2f | %s | %s | %s |' % (row['run_name'], row['status'], row['cumulative_process_seconds'] / 60, row['usage'].get('model_requests', '未启动'), row['visits'], row.get('category', '')))
    lines += ['', '所有时间片、请求、token和生成额度累计；不以跳过难例缩短统计耗时。', '模型常驻与几何验收不变；人工介入次数需结合冻结源码核验，不能从完成状态推断。']
    (batch / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return progress

def deliver_report(batch, render=None):
    batch = Path(batch)
    queue = read(batch / 'queue.json')
    binding = object_hash(dict(status=queue['status'], cases=queue['cases']))
    path = batch / 'gallery_delivery.json'
    record = read(path) if path.exists() else {}
    if record.get('binding') != binding:
        record = dict(binding=binding, status='pending', attempts=0, geometry_rerun=False)
    if record['status'] == 'complete' and (batch / 'index.html').exists():
        return record
    maximum = 1 + read(batch / 'plan.json')[policy.POLICY]['settings']['delivery_retries']
    while record['attempts'] < maximum:
        record['attempts'] += 1
        save(path, record)
        try:
            if render is None:
                from ops.stability_results_v1 import render
            render(batch)
            page = (batch / 'index.html').read_text()
            count = len(read(batch / 'plan.json')['cases'])
            page = page.replace('十例稳定性', '%d例 · 统一默认流程' % count).replace('v1 十例结果', 'v1 本轮结果')
            page = page.replace('/10。', '/%d。' % count)
            temporary = batch / 'index.workflow.tmp'
            temporary.write_text(page)
            temporary.replace(batch / 'index.html')
            record.update(status='complete', output=str(batch / 'index.html'))
            record.pop('reason', None)
            save(path, record)
            return record
        except Exception as error:
            record.update(status='pending', reason=type(error).__name__ + ': ' + str(error)[:1200])
            save(path, record)
            from unattended_policy_v1 import classify
            if classify(error)['scope'] == 'batch':
                break
    return record

def choose(rows, now, continuous=False):
    if continuous:
        started = [row for row in rows if row['status'] == 'deferred' or (row['status'] == 'pending' and row.get('launches', 0))]
        if started:
            row = started[0]
            return row if row.get('ready_at', 0) <= now else None
    pending = [row for row in rows if row['status'] == 'pending']
    if pending:
        return pending[0]
    ready = [row for row in rows if row['status'] == 'deferred' and row.get('ready_at', 0) <= now]
    return min(ready, key=lambda row: (row.get('launches', 0), row.get('ready_at', 0))) if ready else None

def settle(row, result, plan, remaining, now):
    row.setdefault('attempt_results', []).append(result)
    row['result'] = result
    if result.get('category') == 'operator_pause':
        row.update(status='deferred', ready_at=now)
        return 'operator_pause'
    if result.get('scope') == 'batch':
        row['status'] = 'pending'
        return 'pause'
    category = result.get('category')
    configuration = plan[policy.POLICY]['settings']
    limit = configuration['delivery_retries'] if category == 'delivery_incomplete' else configuration.get('request_resumes', plan['execution']['request_resumes'])
    count_key = 'delivery_retries' if category == 'delivery_incomplete' else 'request_resumes'
    cooperative = category == 'cooperative_slice'
    can_retry = result.get('retryable') and (remaining > 0 or category == 'delivery_incomplete')
    if can_retry and (cooperative or row.get(count_key, 0) < limit):
        if not cooperative:
            row[count_key] = row.get(count_key, 0) + 1
        row.update(status='deferred', resumes=row.get('resumes', 0) + 1, ready_at=now + (0 if cooperative else plan['execution']['cooldown_seconds']))
    elif cooperative:
        row.update(status='unresolved', result=dict(result, status='unresolved', retryable=False, category='run_budget'))
    elif result['status'] == 'delivery_pending':
        row['status'] = 'execution_failed'
    else:
        row['status'] = result['status']
    return 'continue'

def compact_terminal(directory, row):
    directory = Path(directory)
    if row['status'] != 'unresolved' or not (directory / 'spec.json').is_file():
        return
    (spec, state) = (read(directory / 'spec.json'), read(directory / 'state.json'))
    if policy.POLICY not in spec or spec.get('key_delivery_v1', {}).get('keep_debug', True) or state.get('status') not in ('paused_needs_evidence', 'paused_no_progress', 'paused_resource_budget', 'paused_action_contract') or any((item.get('status') in ('reserved', 'started', 'uncertain', 'running') for item in state.get('transactions', []) + state.get('attempts', []) + state.get('diagnostics', []))):
        return
    from resumable_storage_v1 import compact_copies
    from pipeline_core.state import State
    from pipeline_core.state_dependencies import current_state_services
    try:
        with (directory / 'runner.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            policy.verify(directory)
            result = compact_copies(State(directory, current_state_services(HERE)))
        row['terminal_storage'] = dict(status='checkpoint_retained', released_bytes=result['released_bytes'], key_artifacts_preserved=True, resumable=True, geometry_verdict='not_established', reason='A technical or evidence pause is not authorization to abandon the run')
    except (OSError, ValueError, RuntimeError) as error:
        row['terminal_storage'] = dict(status='pending', reason=str(error)[:800], geometry_rerun=False)
        from unattended_policy_v1 import classify
        if classify(error)['scope'] == 'batch':
            raise
