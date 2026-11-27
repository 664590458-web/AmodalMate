import argparse
import json
from pathlib import Path

from config import HERE, RUN, digest, read, save


def collect():
    state = read(RUN / 'state.json')
    journal_path = RUN / 'agent_run/journal.json'
    journal = read(journal_path) if journal_path.exists() else {}
    release = read(RUN / 'release.json')
    changed = [path for path, checksum in release['files'].items() if digest(path) != checksum]
    current = {stage: next((attempt for attempt in state['attempts'] if attempt['id'] == state['current'][stage]), None)
        for stage in state['stages']}
    phases = {stage: None if attempt is None else dict(attempt=attempt['id'], status=attempt['status'],
        hard_pass=attempt.get('receipt', {}).get('hard_pass')) for stage, attempt in current.items()}
    records = journal.get('tools', [])
    result = dict(status=state['status'], stages=phases, stop_reason=state.get('stop_reason'),
        last_external_action=None if not records else dict(name=records[-1]['name'], status=records[-1]['status']),
        pending_model_response=journal.get('pending_response'),
        generation_calls={stage: sum(attempt['stage'] == stage and attempt['operation'] == 'default' for attempt in state['attempts'])
            for stage in ('mm', 'trellis')},
        frozen_tool_changes=changed, runtime_main_session_decisions=0,
        external_controller_complete=state['status'] == 'complete',
        static_assembly_pass=False, GT_recovery_scored=False, visible_protection_pass=False,
        setup_by_main_before_run=True, independent_execution_claim_scope='Stage decisions and tool invocations after frozen launch only, not autonomous construction of the software framework.')
    if current['assembly']:
        root = RUN / current['assembly']['id'] / 'workspace/cases/slot_001'
        report = root / 'outputs/stage_assembly/results.json'
        if report.exists():
            assembly = read(report)
            result['assembly_metrics'] = {key: value for key, value in assembly.items() if key not in ('all_records', 'feasible_poses')}
            result['static_assembly_pass'] = bool(state['status'] == 'complete' and assembly['passed'] and not changed)
    usage = RUN / 'agent_run/resource_usage.json'
    if usage.exists():
        result['external_agent_usage'] = read(usage)
    if state['reviews']:
        result['latest_review'] = state['reviews'][-1]
    if state['issues']:
        result['latest_issue'] = state['issues'][-1]
    if journal.get('assessment_not_acceptance'):
        result['external_stop_message'] = journal['assessment_not_acceptance']
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write-report', action='store_true')
    arguments = parser.parse_args()
    result = collect()
    if arguments.write_report:
        save(HERE / 'observed_result.json', result, replace=True)
        lines = ['# slot_001 agent独立运行记录', '', '此文件只汇总，不修改预测、模型、审核或决策。', '',
            '## 当前状态', '', '- 状态：`' + result['status'] + '`',
            '- 外部控制器全流程完成：' + str(result['external_controller_complete']),
            '- 静态装配通过：' + str(result['static_assembly_pass']),
            '- 运行后工具变更：' + str(len(result['frozen_tool_changes'])),
            '- 主会话运行中修复/姿态决策：0；启动前输入与工具配置由主会话完成。',
            '- GT恢复与完整可见区保护尚未评分，不写为通过。', '', '| 阶段 | 当前版本 | 状态 |', '|---|---|---|']
        for stage, row in result['stages'].items():
            lines.append('| ' + stage + ' | ' + ('— | 未运行' if row is None else row['attempt'] + ' | ' + row['status']) + ' |')
        if result.get('stop_reason'):
            lines += ['', '## agent停止原因', '', result['stop_reason']]
        if result.get('latest_review'):
            lines += ['', '## 最后审核记录', '', result['latest_review']['reason']]
        lines += ['', '详细工具/API记录见 `run/agent_run/`；全部阶段版本与失败保留在 `run/attempts/`。',
            '若需要主会话修改工具或代做修复，只能另建辅助续跑，不能覆盖本次独立性结论。']
        (HERE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
