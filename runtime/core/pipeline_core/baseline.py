import argparse
import ast
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time

from .layout import CHECKOUT as WORKSPACE, NATIVE as LEGACY_ROOT
from .storage import digest, lock, object_hash, read, save, verify_files


AUDIT = WORKSPACE / 'work/qualification'
BATCHES = ('review_ten_20261103_v1', 'review_extra_ten_20261103_v1')
SOURCE_FOLDERS = ('ops', 'selection', 'knowledge', 'tools', 'protocols', 'vendor')


def source_files(root):
    files = set(root.glob('*.py')) | set(root.glob('*.json'))
    for folder in SOURCE_FOLDERS:
        files.update(path for path in (root / folder).rglob('*') if path.is_file()
            and not path.is_symlink() and '__pycache__' not in path.parts
            and path.suffix in ('.py', '.json', '.md', '.txt', '.yaml', '.yml', '.toml'))
    return sorted(files)


def dependencies(paths):
    result = {}
    for path in paths:
        if path.suffix != '.py':
            continue
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeError):
            result[str(path)] = dict(parseable=False)
            continue
        imports, dynamic, mutations, classes = [], [], [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append('.' * node.level + (node.module or ''))
            elif isinstance(node, ast.ClassDef):
                classes.append(dict(name=node.name, line=node.lineno,
                    bases=[ast.unparse(base) for base in node.bases]))
            elif isinstance(node, ast.Call):
                function = ast.unparse(node.func)
                if function in ('patch', 'patch.object', 'setattr'):
                    mutations.append(dict(line=node.lineno, expression=ast.unparse(node)))
                if any(term in function for term in ('import_module', 'spec_from_file_location',
                        'Popen', 'subprocess.run')) or function == 'load':
                    dynamic.append(dict(line=node.lineno, expression=ast.unparse(node)))
        result[str(path)] = dict(parseable=True, imports=sorted(set(imports)),
            dynamic_dependencies=dynamic, runtime_mutations=mutations, classes=classes)
    return result


def observe_run(run):
    names = ('state.json', 'spec.json', 'release.json', 'resource_usage.json', 'authorization.json',
        'unattended/worker_progress.json', 'workflow/delivery.json', 'inputs.json')
    files = [run / name for name in names if (run / name).is_file()]
    files.extend(run.glob('agents/*/api_ledger.json'))
    before = {str(path): digest(path) for path in files}
    state = read(run / 'state.json')
    after = {str(path): digest(path) for path in files}
    pending = [record for record in state.get('transactions', [])
        if record.get('status') in ('reserved', 'started', 'uncertain')]
    unused = not state.get('attempts') and not state.get('transactions') and not any(run.glob('agents/*/api_ledger.json'))
    return dict(status=state['status'], coherent_read=before == after,
        unused=unused, pending_transactions=len(pending), files=after,
        checkpoint=False, purpose='observation_only_not_a_restore_point')


def capture(root=LEGACY_ROOT, audit=AUDIT, batches=BATCHES):
    root, audit = Path(root).resolve(), Path(audit).resolve()
    if audit.is_relative_to(root) or root.is_relative_to(audit):
        raise ValueError('Baseline must be outside the production tree')
    with lock(audit / 'capture.lock'):
        if (audit / 'baseline.json').exists():
            raise ValueError('Baseline already exists; do not overwrite it')
        bound, batch_records, observations = {}, {}, {}
        for name in batches:
            batch = root / 'batches' / name
            plan, queue = read(batch / 'plan.json'), read(batch / 'queue.json')
            for path, checksum in plan['scripts'].items():
                if path in bound and bound[path] != checksum:
                    raise ValueError('Active batches disagree about source: ' + path)
                bound[path] = checksum
            batch_records[name] = dict(plan=plan, queue_observation=queue,
                plan_sha256=digest(batch / 'plan.json'))
            for row in queue['cases']:
                run = root / 'runs' / row['run_name']
                observations[row['run_name']] = observe_run(run)
        verify_files(bound)
        files = source_files(root)
        before = {str(path): digest(path) for path in files}
        destination = audit / 'baseline_root'
        if destination.exists():
            raise ValueError('Incomplete capture exists; inspect before retrying')
        for path in files:
            target = destination / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if digest(target) != before[str(path)]:
                raise ValueError('Source changed while copying: ' + str(path))
        all_sources = dict(bound)
        all_sources.update(before)
        archive_path = audit / 'frozen_sources.tar.gz'
        with tarfile.open(archive_path, 'w:gz') as archive:
            for name in sorted(all_sources):
                archive.add(name, arcname=name.lstrip('/'), recursive=False)
        verify_files(all_sources)
        save(audit / 'dependencies.json', dependencies(files))
        record = dict(version='pipeline_consolidation_baseline_v1', at=time.time(), root=str(root),
            source_files=all_sources, production_files=before, batches=batch_records,
            runs=observations, python=sys.version, executable=sys.executable,
            archive_sha256=digest(archive_path), production_unmodified=True,
            environment=dict(OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
            safe_state_checkpoint_pending=True)
        record['source_version'] = object_hash(all_sources)
        save(audit / 'baseline.json', record)
        for path in destination.rglob('*'):
            if path.is_file():
                path.chmod(0o444)
        for path in (archive_path, audit / 'baseline.json', audit / 'dependencies.json'):
            path.chmod(0o444)
        return dict(source_version=record['source_version'], files=len(all_sources),
            batch_count=len(batch_records), checkpoint=False)


def main():
    parser = argparse.ArgumentParser(description='Capture a verified source baseline without pausing production')
    parser.add_argument('--root', type=Path, default=LEGACY_ROOT)
    parser.add_argument('--audit', type=Path, default=AUDIT)
    args = parser.parse_args()
    print(capture(args.root, args.audit))


if __name__ == '__main__':
    main()
