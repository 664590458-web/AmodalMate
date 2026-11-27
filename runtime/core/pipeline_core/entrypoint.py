import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .binding import DispatchAuthorization, verify_runtime_binding
from .layout import CHECKOUT as PROJECT, NATIVE as SOURCE
from .processes import same_process
from .storage import digest, object_hash, read, verify_files

DEVICES = dict(mm=os.environ.get('AMODAL_MATE_MM_DEVICE', '1'),
               trellis=os.environ.get('AMODAL_MATE_TRELLIS_DEVICE', '3'))


def canonical_batch(path, source=SOURCE):
    path = Path(path).absolute()
    if path != path.resolve() or path.parent != source / 'batches':
        raise ValueError('New CVPR batches must belong to the current project; legacy paths are read-only')
    return path


def status(batch, source=SOURCE):
    batch = canonical_batch(batch, source)
    plan = read(batch / 'plan.json') if (batch / 'plan.json').is_file() else {}
    queue = read(batch / 'queue.json') if (batch / 'queue.json').is_file() else dict(status='not_prepared')
    host_path = source / 'resident_pool_v1/host.json'
    host = read(host_path) if host_path.is_file() else {}
    cases = []
    for row in plan.get('cases', []):
        directory = source / 'runs' / row['run_name']
        state = read(directory / 'state.json') if (directory / 'state.json').is_file() else {}
        binding_path = directory / 'core_runtime/binding.json'
        binding = read(binding_path) if binding_path.is_file() else {}
        cases.append(dict(run_name=row['run_name'], source_joint=row['source_joint'],
            status=state.get('status', 'not_initialized'), release=binding.get('release'),
            memory_snapshot=state.get('memory_snapshot')))
    return dict(project='AmodalMate', project_directory=str(PROJECT), source_root=str(source),
        batch=str(batch), queue=queue, expected_devices=DEVICES, cases=cases,
        resident=dict(status=host.get('status', 'not_started'), alive=same_process(host.get('process')),
            devices=host.get('devices'), pool_id=host.get('pool_id')))


def validate_batch(batch, authorization, source=SOURCE):
    batch = canonical_batch(batch, source)
    plan = read(batch / 'plan.json')
    guard = read(batch / 'input_preflight.json')
    if guard.get('passed') is not True or guard.get('plan_sha256') != digest(batch / 'plan.json'):
        raise ValueError('Input preflight is missing, failed or belongs to another plan')
    verify_files(guard['files'])
    names = [row['run_name'] for row in plan['cases']]
    if not names or len(names) != len(set(names)):
        raise ValueError('Batch must have unique explicitly authorized cases')
    if plan['execution']['minimum_free_disk_gib'] != 10:
        raise ValueError('The authorized disk safety line is 10 GiB')
    permit = DispatchAuthorization(authorization, source)
    from .evaluation_memory import validate_batch as validate_evaluation
    evaluation = validate_evaluation(plan, permit.record, source)
    historical = permit.record.get('historical_rows', {})
    if historical:
        rows = {row['run_name']: row for row in read(batch / 'queue.json')['cases']}
        if not set(historical).issubset(names):
            raise ValueError('Historical hold contains an unknown case')
        for name, checksum in historical.items():
            row = rows.get(name, {})
            result = row.get('result', {})
            completed = row.get('status') == 'complete' and result.get('completion') is True
            isolated = (row.get('status') in ('execution_failed', 'unresolved')
                and result.get('scope') == 'case' and result.get('retryable') is False
                and result.get('category') in ('case_pause', 'action_contract', 'technical_recovery_unresolved',
                    'workload_exceeded', 'unresolved_geometry', 'case_budget'))
            from .technical_continuation import isolated as technical_isolated
            isolated = isolated or (row.get('status') in ('execution_failed', 'unresolved')
                and technical_isolated(result, permit.record))
            if object_hash(row) != checksum or not (completed or isolated):
                raise ValueError('Historical hold changed or is not a completed/isolated stopped case: ' + name)
    releases, snapshots = set(), {}
    for row in plan['cases']:
        if row.get('source_split') != 'train' and not evaluation:
            raise ValueError('This validation accepts train cases only')
        directory = source / 'runs' / row['run_name']
        if directory.parent != source / 'runs' or directory.resolve() != directory:
            raise ValueError('Noncanonical run path')
        record = read(directory / 'core_runtime/binding.json')
        release = Path(record['release_root'])
        if not release.resolve().is_relative_to(PROJECT):
            raise ValueError('Runtime release must remain in the current project')
        verify_runtime_binding(directory, source, executing_root=release)
        spec = read(directory / 'spec.json')
        if spec.get('serial_resident_v1', {}).get('devices') != DEVICES:
            raise ValueError('Resident GPU binding does not match configured MM and TRELLIS devices')
        if spec.get('GT_for_prediction') is not False:
            raise ValueError('Prediction must not use GT')
        if row['run_name'] not in historical:
            releases.add(release)
        snapshots[row['run_name']] = read(directory / 'state.json')['memory_snapshot']
    if len(releases) != 1:
        raise ValueError('A batch must use one frozen runtime release')
    if (permit.record['batch'] != str(batch) or permit.record['plan_sha256'] != digest(batch / 'plan.json')
            or permit.record['cases'] != names or permit.record['release'] != next(iter(releases)).name):
        raise ValueError('Dispatch authorization must exactly match this batch and its ordered cases')
    return next(iter(releases)), snapshots


class TechnicalStopAuthorization:
    def __init__(self, delegate):
        self.delegate = delegate

    def __call__(self, batch, row, state):
        for previous in state['cases']:
            result = previous.get('result', {})
            isolated = (result.get('scope') == 'case' and result.get('category') in
                ('case_pause', 'action_contract', 'technical_recovery_unresolved', 'workload_exceeded', 'case_budget')
                and result.get('retryable') is False)
            from .technical_continuation import isolated as technical_isolated
            isolated = isolated or technical_isolated(result, getattr(self.delegate, 'record', {}))
            if (previous.get('run_name') != row['run_name'] and not result.get('completion')
                    and not isolated
                    and result.get('category') not in (None, 'unresolved_geometry')
                    and previous.get('status') not in ('pending', 'running', 'deferred')):
                raise RuntimeError('Batch paused after technical failure: ' + previous['run_name']
                    + ': ' + str(result.get('category')))
        return self.delegate(batch, row, state)


def bound_command(mode, batch, authorization, release):
    return [sys.executable, '-u', '-B', '-m', 'pipeline_core.entrypoint', mode,
        '--batch', str(batch), '--authorization', str(authorization), '--execute-bound',
        *(['--send'] if mode == 'run' else [])]


def main(argv=None):
    parser = argparse.ArgumentParser(description='AmodalMate bound controller')
    parser.add_argument('mode', choices=('status', 'preflight', 'run', 'assembly-policy'))
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--authorization', type=Path)
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--execute-bound', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.mode == 'assembly-policy':
            from .assembly_display import POLICY, binding
            print(json.dumps({POLICY: binding()}, ensure_ascii=False, indent=2))
            return 0
        if args.batch is None or (args.mode != 'status' and args.authorization is None):
            raise ValueError('Provide --batch and, for preflight/run, a fresh --authorization')
        batch = canonical_batch(args.batch)
        if args.mode == 'status':
            print(json.dumps(status(batch), ensure_ascii=False, indent=2))
            return 0
        if args.mode == 'run' and not args.send:
            raise ValueError('Paid execution requires explicit --send')
        release, snapshots = validate_batch(batch, args.authorization)
        if not args.execute_bound:
            environment = dict(os.environ, AMODAL_MATE_ROOT=str(PROJECT), PYTHONPATH=str(release), PYTHONDONTWRITEBYTECODE='1')
            return subprocess.run(bound_command(args.mode, batch, args.authorization, release),
                cwd=release, env=environment).returncode
        if Path(__file__).resolve().parent.parent != release:
            raise ValueError('Refuse mutable/unbound runtime execution')
        sys.path[:0] = list(map(str, (SOURCE, SOURCE / 'ops', SOURCE / 'selection',
            SOURCE / 'vendor/controller_http', SOURCE.parents[1])))
        from stability_runtime_bootstrap_v1 import bootstrap
        bootstrap()
        from .dependencies import verify_startup
        from .batch import verify_batch
        plan = verify_batch(batch)
        historical = DispatchAuthorization(args.authorization, SOURCE).record.get('historical_rows', {})
        for row in plan['cases']:
            if row['run_name'] not in historical:
                verify_startup(SOURCE / 'runs' / row['run_name'], SOURCE)
        if args.mode == 'preflight':
            print(json.dumps(dict(passed=True, live_requests=False, release=release.name,
                devices=DEVICES, memory_snapshots=snapshots), ensure_ascii=False))
            return 0
        from .runtime import run_batch
        authorization = TechnicalStopAuthorization(DispatchAuthorization(args.authorization, SOURCE))
        run_batch(SOURCE, batch, authorization)
        return 0 if read(batch / 'queue.json')['status'] == 'finished' else 2
    except (ValueError, PermissionError, FileNotFoundError, RuntimeError) as error:
        print(json.dumps(dict(status='blocked', reason=str(error), execution_not_authorized_by_this_error=True),
            ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
