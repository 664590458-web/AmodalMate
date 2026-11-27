from unattended_policy_v1 import classify, latest_request
import csv
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from common import CPU, HERE, digest, object_hash, read, save, verify
from unattended_execution_v1 import AdoptedProcess, process_identity, same_process, terminate_owned

TERMINAL = frozenset(('complete', 'unresolved', 'execution_failed', 'cancelled'))

def outcome(directory):
    directory = Path(directory)
    if not (directory / 'state.json').exists():
        return dict(status='execution_failed', completion=False, category='startup_failure', retryable=False, scope='case', geometry_verdict='not_established')
    state = read(directory / 'state.json')
    fault = classify(state=state, ledger=latest_request(directory, state))
    exit_path = directory / 'unattended/case_exit.json'
    if exit_path.exists() and read(exit_path).get('error'):
        fault = read(exit_path)['classification']
    if state['status'] == 'complete':
        from pipeline_core.retention import verify_delivery
        try:
            manifest = read(directory / 'delivery/manifest.json')
            verify_delivery(directory, manifest)
            if not any((row['path'].endswith('/stage_assembly/assembly.glb') for row in manifest['files'])):
                raise ValueError('Final assembly model missing')
            return dict(status='complete', completion=True, controller_status=state['status'], category='complete', retryable=False, scope='case', geometry_verdict='accepted')
        except (OSError, ValueError, KeyError) as error:
            return dict(status='execution_failed', completion=False, controller_status='complete', category='delivery_incomplete', retryable=True, scope='case', reason=str(error)[:1200], geometry_verdict='accepted_delivery_pending')
    unresolved = any((row['status'] in ('reserved', 'started', 'uncertain') for row in state['transactions']))
    if unresolved:
        journal = directory / 'unattended/decision.json'
        phase = read(journal).get('phase') if journal.exists() else None
        fault = dict(category='checkpoint_recovery' if phase in ('requesting', 'decided', 'executed') else 'uncertain_execution', retryable=phase in ('requesting', 'decided', 'executed'), scope='case', geometry_verdict='not_established')
    elif state['status'] == 'active' and (not exit_path.exists()):
        fault = dict(category='checkpoint_recovery', retryable=True, scope='case', geometry_verdict='not_established')
    status = 'cancelled' if state['status'] == 'cancelled_by_user' else 'unresolved' if state['status'] in ('paused_resource_budget', 'paused_needs_evidence', 'paused_no_progress') else 'execution_failed'
    return dict(fault, status=status, completion=False, controller_status=state['status'], reason=state.get('stop_reason'), current=state.get('current'))

def publish(batch):
    queue = read(batch / 'queue.json')
    rows = queue['cases']
    progress = dict(status=queue['status'], current=queue.get('current'), updated_at=time.time(), cases=[dict(run_name=row['run_name'], **row.get('result', dict(status=row['status']))) for row in rows], complete=sum((row['status'] == 'complete' for row in rows)), processed=sum((row['status'] in TERMINAL for row in rows)), total=len(rows), automatic_resumes=sum((row['resumes'] for row in rows)), manual_interventions=None)
    save(batch / 'progress.json', progress)
    lines = ['# v1 无人值守执行报告', '', '队列状态：' + queue['status'], '', '完成 %d / %d；处理结束不等于装配成功。' % (progress['complete'], len(rows)), '', '| 样本 | 状态 | 自动接续 | 原因类别 |', '| --- | --- | ---: | --- |']
    for row in rows:
        lines.append('| %s | %s | %s | %s |' % (row['run_name'], row['status'], row['resumes'], row.get('result', {}).get('category', '')))
    lines += ['', '不增加生成次数或验收豁免；失败、跳过和用户取消不计作装配成功。', '两模型由独立常驻宿主管理，调度退出不释放模型。', '零人工修改须结合冻结源与运行记录核验，不能仅凭本报告视为已证明稳定。']
    (batch / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return progress
