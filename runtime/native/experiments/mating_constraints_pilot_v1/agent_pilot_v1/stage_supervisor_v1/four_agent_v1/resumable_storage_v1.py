from collections import defaultdict
from pathlib import Path
import time

from common import digest, object_hash, read, save
from artifact_retention_v1 import files_under, MARKER


POLICY = 'resumable_storage_v1'
COPY_FOLDERS = ('inputs', 'outputs', 'trials', 'history', 'cache')


def regular(path, root):
    path, root = Path(path), Path(root)
    return (path.is_file() and path.resolve().is_relative_to(root.resolve())
        and not any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root)))


def sources(state):
    run = state.directory
    index = defaultdict(list)
    for side, files in read(run / 'inputs.json').items():
        for relative, checksum in files.items():
            path = run / ('input_' + side) / relative
            if regular(path, run):
                index[checksum].append(path)
    for attempt in state.data.get('attempts', []):
        if attempt.get('status') == 'running':
            continue
        root = run / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
        for relative, checksum in attempt.get('files', {}).items():
            path = root / relative
            if regular(path, root):
                index[checksum].append(path)
    for diagnostic in state.data.get('diagnostics', []):
        if diagnostic.get('status') not in ('completed', 'failed'):
            continue
        root = run / 'diagnostics' / diagnostic['id'] / 'sandbox'
        for relative, checksum in diagnostic.get('artifact_files', {}).items():
            path = root / relative
            if regular(path, root):
                index[checksum].append(path)
    return index


def compact_copies(state, identities=None, dry_run=False):
    run = state.directory
    if (run / MARKER).exists():
        return dict(status='already_archived', released_bytes=0, removed_files=0)
    original_hash = digest(run / 'state.json')
    index = sources(state)
    checksum_cache = {}

    def checksum(path):
        info = path.stat()
        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if key not in checksum_cache:
            checksum_cache[key] = digest(path)
        return checksum_cache[key]

    removed, skipped, released, candidates = [], [], 0, 0
    for diagnostic in state.data.get('diagnostics', []):
        if diagnostic.get('status') not in ('completed', 'failed') or (identities is not None and diagnostic['id'] not in identities):
            continue
        root = run / 'diagnostics' / diagnostic['id'] / 'workspace/cases' / state.spec['case_id']
        if diagnostic.get('root') and Path(diagnostic['root']) != root:
            skipped.append(dict(diagnostic=diagnostic['id'], reason='workspace_binding_changed'))
            continue
        if not root.exists() or any(parent.is_symlink() for parent in (root, *root.parents) if parent.is_relative_to(run)):
            continue
        for folder in COPY_FOLDERS:
            target = root / folder
            if not target.exists() or target.is_symlink():
                continue
            for path in files_under(target):
                if not regular(path, target):
                    continue
                identity = checksum(path)
                canonical = next((source for source in index.get(identity, [])
                    if regular(source, run) and checksum(source) == identity), None)
                if canonical is None:
                    continue
                candidates += 1
                info = path.stat()
                row = dict(path=str(path.relative_to(run)), source=str(canonical.relative_to(run)),
                    sha256=identity, bytes=info.st_size)
                if not dry_run:
                    if digest(run / 'state.json') != original_hash:
                        raise ValueError('Run state changed during locked storage maintenance')
                    if checksum(path) != identity or checksum(canonical) != identity:
                        raise ValueError('Duplicate or canonical source changed before removal')
                    path.unlink()
                    released += info.st_blocks * 512 if info.st_nlink == 1 else 0
                removed.append(row)
    record = dict(policy=POLICY, at=time.time(), dry_run=dry_run, removed_files=0 if dry_run else len(removed),
        candidate_files=candidates, candidate_bytes=sum(row['bytes'] for row in removed), released_bytes=released,
        copies=removed, skipped=skipped, state_unchanged=digest(run / 'state.json') == original_hash,
        resumable=True, evidence_sandboxes_preserved=True, stage_models_preserved=True)
    if not dry_run and removed:
        path = run / 'storage_maintenance.json'
        history = read(path) if path.exists() else dict(policy=POLICY, operations=[])
        history['operations'].append(record)
        save(path, history)
    return record
