import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

from .baseline import AUDIT, LEGACY_ROOT, WORKSPACE
from .storage import digest, object_hash, read, save, verify_files


def isolated_tree(audit):
    destination = audit / 'isolated_root'
    if not destination.exists():
        shutil.copytree(audit / 'baseline_root', destination)
        for path in destination.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        fixtures = audit / 'fixtures/isolated_root'
        for name in ('memory', 'method_memory_v1', 'releases'):
            shutil.copytree(fixtures / name, destination / name,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name in ('reports', 'runs', 'batches'):
            (destination / name).mkdir(exist_ok=True)
    fixtures = audit / 'fixtures/isolated_root'
    additions = {}
    for path in fixtures.glob('test_*.py'):
        target = destination / path.name
        if not target.exists():
            shutil.copyfile(path, target)
            additions[str(path)] = digest(path)
    if additions:
        manifest = audit / 'test_fixture_sources.json'
        prior = read(manifest) if manifest.exists() else {}
        save(manifest, dict(prior, **additions))
    return destination


def run_suite(name, arguments, isolated, audit, read_only_mounts=()):
    command = ['bwrap', '--die-with-parent', '--unshare-net', '--ro-bind', '/', '/',
        '--bind', str(isolated), str(LEGACY_ROOT)]
    for source, target in read_only_mounts:
        command.extend(['--ro-bind', str(source), str(target)])
    command.extend(['--proc', '/proc', '--tmpfs', '/tmp',
        '--chdir', str(LEGACY_ROOT), '--setenv', 'PYTHONPATH',
        ':'.join(map(str, (WORKSPACE / 'runtime/core', LEGACY_ROOT, LEGACY_ROOT / 'ops', LEGACY_ROOT / 'selection',
            LEGACY_ROOT.parent))), '--setenv', 'OPENBLAS_NUM_THREADS', '2', '--setenv', 'OMP_NUM_THREADS', '2',
        sys.executable, '-B', *arguments])
    started = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True, timeout=600)
    output = result.stdout + result.stderr
    path = audit / (name + '.log')
    path.write_text(output)
    matched = re.search(r'Ran (\d+) tests?', output)
    report = dict(name=name, returncode=result.returncode, tests=int(matched.group(1)) if matched else 0,
        seconds=time.perf_counter() - started,
        failures=[line for line in output.splitlines() if line.startswith(('ERROR:', 'FAIL:'))],
        network_disabled=True, production_read_only=True, log_sha256=digest(path))
    save(audit / (name + '.json'), report)
    print(report, flush=True)
    if result.returncode:
        print('\n'.join(output.splitlines()[-90:]), flush=True)
    return report


def restore_drill(audit, isolated, candidate_sources):
    baseline = read(audit / 'baseline.json')
    archive_path = audit / 'frozen_sources.tar.gz'
    if digest(archive_path) != baseline['archive_sha256']:
        raise ValueError('Baseline archive changed')
    restored = audit / 'restore_rehearsals' / str(time.time_ns())
    restored.mkdir(parents=True)
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive.getmembers():
            absolute = Path('/') / member.name
            if not member.isfile() or not absolute.is_relative_to(LEGACY_ROOT) or str(absolute) not in baseline['source_files']:
                raise ValueError('Unexpected archive member')
            target = restored / absolute.relative_to(LEGACY_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('wb') as destination:
                shutil.copyfileobj(source, destination)
            if digest(target) != baseline['source_files'][str(absolute)]:
                raise ValueError('Restored source mismatch')
    for name in ('memory', 'method_memory_v1', 'releases', 'runs', 'batches'):
        shutil.copytree(isolated / name, restored / name)
    for path in isolated.glob('test_*.py'):
        if not (restored / path.name).exists():
            shutil.copyfile(path, restored / path.name)
    (restored / 'reports').mkdir(exist_ok=True)
    result = run_suite('restored_startup', ['-m', 'pipeline_core.tests.restore_probe'], restored, audit)
    record = dict(passed=result['returncode'] == 0,
        full_restore_and_startup_drill_completed=result['returncode'] == 0,
        restored_source_count=len(baseline['source_files']), archive_sha256=digest(archive_path),
        restored_root=str(restored), candidate_sources=candidate_sources,
        startup_report=result, production_overwritten=False, state_restoration=False,
        requests_replayed=False, costs_reset=False)
    save(audit / 'restore_drill.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description='One-time isolated regression, not a recurring checker')
    parser.add_argument('--audit', type=Path, default=AUDIT)
    args = parser.parse_args()
    candidate_sources = {str(path): digest(path) for path in (WORKSPACE / 'runtime/core/pipeline_core').rglob('*.py')}
    baseline = read(args.audit / 'baseline.json')
    verify_files(baseline['source_files'])
    extra = args.audit / 'entrypoint_baseline.json'
    if extra.exists():
        verify_files(read(extra)['source_files'])
    previous = args.audit / 'regression.json'
    if previous.exists():
        history = args.audit / 'validation_attempts' / str(time.time_ns())
        history.mkdir(parents=True)
        for stem in ('regression', 'recovery_baseline', 'recovery_core', 'core_unit', 'unchanged_contracts',
                'context_core', 'controller_core', 'batch_core', 'runtime_replay', 'cpu_integration',
                'live_trace', 'publication_core', 'geometry_review_core', 'transport_core', 'restore_drill', 'restored_startup'):
            for suffix in ('.json', '.log'):
                path = args.audit / (stem + suffix)
                if path.exists():
                    shutil.copyfile(path, history / path.name)
    isolated = isolated_tree(args.audit)
    reports = []
    for mode in ('baseline', 'core'):
        reports.append(run_suite('recovery_' + mode, ['-m', 'pipeline_core.tests.recovery_replay', '--mode', mode],
            isolated, args.audit))
    reports.append(run_suite('core_unit', ['-m', 'unittest', '-v', 'pipeline_core.tests.test_core',
        'pipeline_core.tests.test_transactions', 'pipeline_core.tests.test_sequence',
        'pipeline_core.tests.test_rollout'], isolated, args.audit))
    reports.append(run_suite('unchanged_contracts', ['-m', 'unittest', '-v',
        'test_mm_regularity_review_v1', 'test_review_efficiency_isolated', 'test_full_current_context_v1',
        'test_workflow_contracts_v1.ContractTests'], isolated, args.audit))
    for name, module in (('context_core', 'test_context'), ('controller_core', 'test_controller'),
            ('batch_core', 'test_batch'), ('runtime_replay', 'test_runtime_replay'),
            ('cpu_integration', 'test_cpu_integration'), ('live_trace', 'test_live_trace'),
            ('publication_core', 'test_publication'), ('geometry_review_core', 'test_geometry_review'),
            ('transport_core', 'test_transport')):
        reports.append(run_suite(name, ['-m', 'unittest', '-v', 'pipeline_core.tests.' + module], isolated, args.audit))
    restoration = restore_drill(args.audit, isolated, candidate_sources)
    verify_files(baseline['source_files'])
    if extra.exists():
        verify_files(read(extra)['source_files'])
    verify_files(candidate_sources)
    record = dict(at=time.time(), suites=reports, passed=restoration['passed'] and all(row['returncode'] == 0 for row in reports),
        tests=sum(row['tests'] for row in reports), production_source_unchanged=True,
        candidate_sources=candidate_sources, candidate_version=object_hash(candidate_sources),
        network_disabled=True, production_read_only=True,
        limitations=['Fixed response/context, transaction, CPU acceptance and queue fixtures are not a live GPU canary.',
            'Synthetic upstream box artifacts are preaccepted only in labeled CPU tests; they do not validate real TRELLIS generation.',
            'An obsolete baseline rollback fixture is explicitly rejected under both current contracts, not reported as its original passing assertion.',
            'Legacy inheritance-introspection tests are replaced by direct full-context equivalence, not by recreating inheritance.'])
    save(args.audit / 'regression.json', record)
    raise SystemExit(not record['passed'])


if __name__ == '__main__':
    main()
