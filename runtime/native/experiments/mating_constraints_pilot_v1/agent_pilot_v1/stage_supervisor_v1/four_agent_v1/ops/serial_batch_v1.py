import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

from common import CPU, digest, object_hash, read, save, verify
from serial_resident_v1 import FILES, Controller, bind_run, request


EXCLUDED = {'cavity_insert', 'corner_seat', 'open_groove', 'shaft_hole'}
ALLOWED = {'noncircular_socket', 'pin_slot', 'planar_mount', 'ball_socket'}
PILOT_TABLES = ROOT.parents[6] / 'work/fixtures/pilot'
CLASSIFICATIONS = PILOT_TABLES / 'classifications.csv'
INVENTORY = PILOT_TABLES / 'joint_sets.csv'
PYTHONS = dict(mm=os.environ.get('AMODAL_MATE_MM_PYTHON'), trellis=os.environ.get('AMODAL_MATE_TRELLIS_PYTHON'))


def stamp():
    return datetime.now().astimezone().isoformat()


def validate_cases(cases, classifications, splits):
    if len(cases) != 3 or len({row['type'] for row in cases}) != 3:
        raise ValueError('Pilot requires exactly three different allowed interface types')
    if len({row['run_name'] for row in cases}) != 3 or len({row['source_joint'] for row in cases}) != 3:
        raise ValueError('Duplicate run or source case')
    for row in cases:
        identity = row['source_joint']
        if row['type'] not in ALLOWED:
            raise ValueError('Reserved test family or skipped shaft-hole family')
        matches = classifications.get(identity, [])
        if not matches or not any(item['primary_type'] == row['type'] for item in matches):
            raise ValueError('Case type has no matching taxonomy evidence')
        if any(EXCLUDED.intersection(part.strip() for part in item['rule_hits'].split('|')) for item in matches):
            raise ValueError('Case also matches an excluded interface family')
        if splits.get(identity) != 'train':
            raise ValueError('Pilot selection must not consume validation/test inputs')
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', row['run_name']):
            raise ValueError('Unsafe run name')


def prepare(config, directory):
    from foreground_fit_v1 import LIMITS  # only used by the legacy three-case planner
    config = read(config)
    if not config.get('user_statement'):
        raise ValueError('Actual batch authorization is required')
    classifications = {}
    for row in csv.DictReader(CLASSIFICATIONS.open()):
        classifications.setdefault(row['joint_set'], []).append(row)
    splits = {row['joint_set']: row['split'] for row in csv.DictReader(INVENTORY.open())}
    validate_cases(config['cases'], classifications, splits)
    rows = []
    for original in config['cases']:
        row = dict(original)
        preview = Path(row['preview']).resolve()
        if not preview.is_relative_to(ROOT / 'selection'):
            raise ValueError('Selection must be isolated under the project')
        if (preview / 'user_approval.json').exists() or (ROOT / 'runs' / row['run_name']).exists():
            raise FileExistsError('Never reuse old authorization or overwrite a run')
        proposal = read(preview / 'proposal.json')
        if proposal['source_joint'] != row['source_joint']:
            raise ValueError('Preview/source mismatch')
        warning = proposal.get('source_warning_decision', {})
        source_warning_allowed = (warning.get('disposition') == 'ignore_source_GT_mesh_overlap_as_selection_blocker'
            and warning.get('generated_acceptance_changed') is False
            and warning.get('prediction_inputs_changed') is False
            and proposal.get('source_audit', {}).get('closed_material') == [True, True])
        if (proposal.get('source_precision_audit_required') or proposal.get('analytic_source_gate_pass') is False
                or proposal.get('analytic_source_gate_pass') is not True and not source_warning_allowed):
            raise ValueError('Unresolved source audit; choose or audit inputs before generation')
        if proposal.get('occluder_shape') != 'single_irregular_foreground_silhouette':
            raise ValueError('This batch requires an irregular occluder')
        for side, hashes in proposal['prediction_input_hashes'].items():
            verify(preview / ('input_' + side), hashes)
        for filename, checksum in proposal['source_hashes'].items():
            if digest(filename) != checksum:
                raise ValueError('Dataset source changed')
        row.update(preview=str(preview), proposal_sha256=digest(preview / 'proposal.json'),
            attachment_type=proposal['attachment_type'], source_split='train', status='pending',
            source_warning=proposal.get('source_warning_decision'), source_audit=proposal.get('source_audit'))
        rows.append(row)
    directory.mkdir(parents=True, exist_ok=False)
    plan = dict(version='serial_batch_v1', workflow='four_agent_v1', created_at=stamp(),
        user_statement=config['user_statement'], authorization_kind='user_delegated_batch_selection',
        user_viewed_exact_previews=False, cases=rows, excluded_types=sorted(EXCLUDED),
        resource_limits=LIMITS, minimum_free_disk_gib=100, gpu_wait_seconds=7200,
        total_wall_seconds=16 * 3600, same_quality_parameters=True, sequential=True,
        resident_roles=['mm', 'trellis'], keep_resident_between_cases=True, release_gpus_after_batch=True,
        automatic_generation_replay=False, taxonomy_sha256=digest(CLASSIFICATIONS),
        scripts={str(ROOT / name): digest(ROOT / name) for name in FILES})
    save(directory / 'plan.json', plan)
    save(directory / 'progress.json', dict(status='prepared', cases=[], updated_at=stamp()))
    report(directory)


def gpu_inventory():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in output.strip().splitlines():
        index, identity, used, total, utilization = [value.strip() for value in line.split(',')]
        rows.append(dict(index=index, uuid=identity, used=int(used), total=int(total), utilization=int(utilization)))
    return rows


def idle_devices(rows):
    return sorted([row for row in rows if row['used'] <= 100 and row['utilization'] <= 5 and row['total'] >= 39000],
        key=lambda row: (-row['total'], row['index']))


def reserve_pair(rows, lock_directory):
    acquired = []
    lock_directory.mkdir(parents=True, exist_ok=True)
    for row in idle_devices(rows):
        stream = (lock_directory / (row['uuid'] + '.lock')).open('a')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            continue
        acquired.append((row, stream))
        if len(acquired) == 2:
            return acquired
    for row, stream in acquired:
        stream.close()
    return []


def terminate(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def report(directory):
    plan, progress = read(directory / 'plan.json'), read(directory / 'progress.json')
    records = {row['run_name']: row for row in progress.get('cases', [])}
    lines = ['# v1 三类型串行批量报告', '', f"更新时间：{stamp()}", '',
        f"批次状态：**{progress['status']}**", '',
        '排除腔体、转角、开口槽；暂跳过孔轴。仅使用训练集，未修改既有测试集划分。',
        '复用模型加载，不复用生成结果或装配通过结论；仍使用最新四角色 v1 的全部审核。', '',
        '| 类型 | 数据 | 状态 | 耗时（分钟） |', '|---|---|---|---|']
    for row in plan['cases']:
        result = records.get(row['run_name'], {})
        seconds = result.get('seconds')
        minutes = f'{seconds / 60:.1f}' if seconds is not None else '—'
        lines.append(f"| {row['type']} | {row['source_joint']} | {result.get('status', 'pending')} | {minutes} |")
    if progress.get('reason'):
        lines.extend(['', '## 当前说明', '', progress['reason']])
    for row in plan['cases']:
        directory_run = ROOT / 'runs' / row['run_name']
        result = records.get(row['run_name'], {})
        lines.extend(['', f"## {row['type']} · {row['source_joint']}", '',
            f"输入预览（完整 A/GT 只用于选例，不交给预测 agent）：", '',
            f"![输入]({row['preview']}/input_review.jpg)", ''])
        if result:
            lines.append('运行结果：`' + result['status'] + '`；' + str(result.get('stop_reason') or ''))
        if row.get('source_warning'):
            lines.append(f"原始 GT 三角网格重叠 {row['source_audit']['source_GT_overlap_mm3']:.6g} mm³，"
                '按用户既定策略只作为源数据告警；未认证 CAD 接触，未修改输入或生成后验收标准。')
        manifest = directory_run / 'delivery/manifest.json'
        if manifest.exists():
            lines.extend(['', f'[关键产物清单]({manifest})'])
            for path in sorted((directory_run / 'delivery').rglob('*')):
                if path.suffix.lower() in ('.glb', '.ply', '.obj', '.jpg', '.png') and path.is_file():
                    lines.append(f'- [{path.relative_to(directory_run / "delivery")}]({path})')
        elif directory_run.exists():
            lines.append('尚无最终交付；不会把阶段产物标成装配成功。')
    lines.extend(['', '## 解释边界', '',
        '- complete 仍不代表精确 GT 恢复、机械锁紧、运动行程或装入路径认证。',
        '- 不把模型常驻直接表述为已测得全流程提速；本批不做冷启动对照。',
        '- 保留 MM 图、TRELLIS 原始/处理后模型与图、适配 A、最终装配模型与图及方法程序。',
        '- 已完成例遵循关键产物精简策略；失败/暂停例保留当前诊断，不删除恢复必需文件。',
        '- 方法库不引入历史案例依赖；后续例在初始化时冻结当时的方法版本。',
        '- 预留三类不参与本批，但此前历史实验与共享零件仍需在正式测试集设计时去重。'])
    (directory / 'README.md').write_text('\n'.join(lines) + '\n')


def run_case(directory, run_name, endpoints, devices):
    from execution_reliability_v1 import initialize_reliability
    from run import initialize_approved
    from state import State
    plan = read(directory / 'plan.json')
    row = next(item for item in plan['cases'] if item['run_name'] == run_name)
    preview = Path(row['preview'])
    if digest(preview / 'proposal.json') != row['proposal_sha256']:
        raise ValueError('Frozen input proposal changed')
    approval = dict(approved=True, user_statement=plan['user_statement'],
        authorization_kind='user_delegated_batch_selection', user_viewed_exact_preview=False,
        selected_under_delegation=True, proposal_sha256=row['proposal_sha256'],
        batch_plan_sha256=digest(directory / 'plan.json'), resource_limits=plan['resource_limits'])
    save(preview / 'user_approval.json', approval)
    run = initialize_reliability(initialize_approved, preview, devices['trellis'], run_name,
        resource_limits=plan['resource_limits'])
    bind_run(run, directory, endpoints, devices)
    state = State(run)
    state.spec['verified_provider_route_v1'] = True
    state.data['spec_hash'] = object_hash(state.spec)
    save(run / 'spec.json', state.spec)
    state.data['directive'] = ('Run this fresh authorized case autonomously through MM, TRELLIS and static assembly. '
        'Specialists own prompts, geometry, interfaces, poses and required acceptance relations. '
        'Use current B-guided qualitative fitting policy, not historical material budgets. '
        'Keep B unchanged and do not access hidden A/GT. Review major TRELLIS shape against the MM image. '
        'No principal-assistant geometry takeover. Model residence only avoids checkpoint reload; '
        'it never waives any independent inspection, specialist review or global final approval.')
    state.commit()
    with (run / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            Controller(run).live()
        finally:
            state = State(run)
            save(directory / (run_name + '_result.json'), dict(run_name=run_name,
                status=state.data['status'], stop_reason=state.data.get('stop_reason'), current=state.data['current'],
                pending=state.data.get('pending'), finished_at=stamp()))


def run_batch(directory):
    from resume_environment import prepare_dependencies
    plan = read(directory / 'plan.json')
    for filename, checksum in plan['scripts'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen batch code changed')
    progress = read(directory / 'progress.json')
    if progress['status'] == 'finished':
        return
    environment, validation = prepare_dependencies()
    save(directory / 'environment.json', validation)
    start = time.monotonic()
    held, services, logs, socket_directory = [], [], [], None
    progress.setdefault('cases', [])
    with (directory / 'batch.lock').open('a') as batch_lock:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while not held:
                if shutil.disk_usage(ROOT).free < plan['minimum_free_disk_gib'] * 1024**3:
                    raise RuntimeError('磁盘剩余空间低于本批预留的 100 GiB；未开始下一例。')
                rows = gpu_inventory()
                held = reserve_pair(rows, ROOT / 'cache/gpu_reservations')
                if held:
                    current = {row['uuid'] for row in idle_devices(gpu_inventory())}
                    if not all(row['uuid'] in current for row, stream in held):
                        for row, stream in held:
                            stream.close()
                        held = []
                        continue
                    break
                progress.update(status='waiting_resources', reason='等待两张空闲显卡；不抢占其他用户任务，尚未启动模型或生成。',
                    gpu_inventory=rows, updated_at=stamp())
                save(directory / 'progress.json', progress)
                report(directory)
                if time.monotonic() - start >= plan['gpu_wait_seconds']:
                    raise RuntimeError('等待两张空闲显卡达到两小时上限；本批暂停，未冒充已执行实验。')
                time.sleep(60)
            devices = {role: held[index][0]['index'] for index, role in enumerate(('mm', 'trellis'))}
            save(directory / 'gpu_reservation.json', dict(devices=devices, inventory=[row for row, stream in held],
                pid=os.getpid(), started_at=stamp(), cooperative_lock_not_system_exclusivity=True))
            socket_directory = Path(tempfile.mkdtemp(prefix='cvpr-resident-'))
            endpoints = {role: str(socket_directory / (role + '.sock')) for role in devices}
            save(directory / 'endpoints.json', endpoints)
            save(directory / 'devices.json', devices)
            for role in devices:
                log = (directory / (role + '_service.log')).open('a')
                logs.append(log)
                clean = {key: value for key, value in environment.items()
                    if not any(word in key.upper() for word in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))}
                clean.update(CUDA_VISIBLE_DEVICES=devices[role], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                    OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                services.append(subprocess.Popen([PYTHONS[role], '-B', str(ROOT / 'resident_generation_v1.py'),
                    '--role', role, '--batch', str(directory), '--endpoint', endpoints[role], '--parent-pid', str(os.getpid())],
                    env=clean, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            progress.update(status='loading_models', reason=None, devices=devices, updated_at=stamp())
            save(directory / 'progress.json', progress)
            report(directory)
            warmup_started = time.monotonic()
            while not all(Path(endpoint).exists() for endpoint in endpoints.values()):
                if any(process.poll() is not None for process in services):
                    raise RuntimeError('常驻模型加载失败；请看对应服务日志，未降级生成参数。')
                if time.monotonic() - warmup_started > 1800:
                    raise RuntimeError('常驻模型加载超过 30 分钟，停止而不重复启动。')
                time.sleep(5)
            for endpoint in endpoints.values():
                if request(endpoint, dict(operation='health'), timeout=10).get('status') != 'ready':
                    raise RuntimeError('Resident health check failed')
            for row in plan['cases']:
                name = row['run_name']
                if any(item['run_name'] == name for item in progress['cases']):
                    continue
                if (ROOT / 'runs' / name).exists() or (Path(row['preview']) / 'user_approval.json').exists():
                    progress['cases'].append(dict(run_name=name, status='needs_manual_resume',
                        stop_reason='Existing execution/authorization is never silently replayed'))
                    continue
                if shutil.disk_usage(ROOT).free < plan['minimum_free_disk_gib'] * 1024**3:
                    raise RuntimeError('磁盘预留不足，暂停后续例子；不删除历史结果。')
                if any(process.poll() is not None for process in services):
                    raise RuntimeError('常驻服务已退出，暂停后续任务而不重复生成。')
                remaining = plan['total_wall_seconds'] - (time.monotonic() - start)
                if remaining < plan['resource_limits']['elapsed_seconds']:
                    raise RuntimeError('批次墙钟预算不足以启动完整下一例。')
                progress.update(status='running', current=name, updated_at=stamp())
                save(directory / 'progress.json', progress)
                report(directory)
                started = time.monotonic()
                with (directory / (name + '.log')).open('x') as stream:
                    child = subprocess.Popen([CPU, '-u', '-B', str(Path(__file__).resolve()), 'case',
                        '--batch', str(directory), '--run-name', name, '--send'], cwd=ROOT, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        child.wait(timeout=plan['resource_limits']['elapsed_seconds'] + 600)
                    finally:
                        terminate(child)
                result_path = directory / (name + '_result.json')
                result = read(result_path) if result_path.exists() else dict(run_name=name,
                    status='execution_interrupted', stop_reason='No terminal controller result; never treat as passed')
                result.update(seconds=time.monotonic() - started, exit_code=child.returncode)
                progress['cases'].append(result)
                save(directory / 'progress.json', progress)
                report(directory)
                if result['status'] == 'paused_external_service' or result['status'] == 'execution_interrupted':
                    raise RuntimeError('公共执行/接口异常，暂停批次；已完成结果和未运行任务均保留。')
            progress.update(status='finished', current=None, reason='三个任务已处理；各例成功与否以表中状态及交付为准。', updated_at=stamp())
        except Exception as error:
            progress.update(status='paused_infrastructure', reason=str(error), updated_at=stamp())
            raise
        finally:
            for process in services:
                terminate(process)
            for log in logs:
                log.close()
            for row, stream in held:
                stream.close()
            if socket_directory is not None:
                shutil.rmtree(socket_directory)
            progress['resident_services_stopped'] = True
            save(directory / 'progress.json', progress)
            report(directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['prepare', 'run', 'case', 'report'])
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args()
    directory = args.batch.resolve()
    if not directory.is_relative_to(ROOT / 'batches'):
        parser.error('Batch must stay in the four-role project batches directory')
    if args.operation == 'prepare':
        if args.config is None:
            parser.error('--config required')
        prepare(args.config, directory)
    elif args.operation == 'report':
        report(directory)
    elif not args.send:
        parser.error('Explicit --send required')
    elif args.operation == 'case':
        run_case(directory, args.run_name, read(directory / 'endpoints.json'), read(directory / 'devices.json'))
    else:
        run_batch(directory)


if __name__ == '__main__':
    main()
