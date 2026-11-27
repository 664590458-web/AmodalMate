import copy
from pathlib import Path
import shutil
import time

from .storage import digest, lock, object_hash, read, save, verify_files


POLICY = 'evaluation_memory_v1'
MODE = 'frozen_test_ten'


def binding(snapshot_root, manifest):
    return dict(version=1, snapshot_root=str(Path(snapshot_root).resolve()),
        manifest=str(Path(manifest).resolve()), manifest_sha256=digest(manifest),
        within_case_learning=True, cross_case_learning=False, publish_to_shared=False)


def configuration(spec):
    value = spec.get(POLICY)
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {'version', 'snapshot_root', 'manifest',
            'manifest_sha256', 'within_case_learning', 'cross_case_learning', 'publish_to_shared'}
            or value['version'] != 1 or value['within_case_learning'] is not True
            or value['cross_case_learning'] is not False or value['publish_to_shared'] is not False):
        raise ValueError('Invalid frozen evaluation memory policy')
    for name in ('snapshot_root', 'manifest'):
        path = Path(value[name])
        if not path.is_absolute() or path != path.resolve():
            raise ValueError('Evaluation memory must use canonical local paths')
    if digest(value['manifest']) != value['manifest_sha256']:
        raise ValueError('Frozen evaluation manifest changed')
    return value


def verify_source(spec):
    policy = configuration(spec)
    if policy is None:
        return None
    root = Path(policy['snapshot_root'])
    manifest = read(policy['manifest'])
    expected = manifest['files']
    actual = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
    if actual != set(expected) or any(path.is_symlink() for path in root.rglob('*')):
        raise ValueError('Frozen evaluation file inventory changed')
    verify_files({str(root / name): checksum for name, checksum in expected.items()})
    if read(root / 'snapshot.json') != manifest['snapshot']:
        raise ValueError('Frozen evaluation snapshot identity changed')
    changes = read(root / 'changes/index.json')
    if changes['entries'] or changes.get('aliases'):
        raise ValueError('Evaluation source must not contain case-local changes')
    return manifest


def copy_initial_snapshot(policy, destination):
    manifest = verify_source({POLICY: policy})
    if manifest is None:
        raise ValueError('Explicit original evaluation snapshot is required')
    destination = Path(destination)
    shutil.copytree(policy['snapshot_root'], destination)
    verify_files({str(destination / name):checksum for name,checksum in manifest['files'].items()})
    verify_source({POLICY: policy})
    return copy.deepcopy(manifest['snapshot'])


def verify_run(directory, *, allow_archived=False):
    directory = Path(directory)
    spec = read(directory / 'spec.json')
    manifest = verify_source(spec)
    if manifest is None:
        return None
    state = read(directory / 'state.json')
    receipt = state.get('memory_start_snapshot', {})
    if (state['memory_snapshot'] != manifest['snapshot']
            or receipt.get('evaluation_policy_hash') != object_hash(spec[POLICY])):
        raise ValueError('Run does not start from the authorized evaluation snapshot')
    if allow_archived and (directory / 'storage_archive.json').is_file():
        return manifest
    root = directory / 'memory'
    expected = {name: checksum for name, checksum in manifest['files'].items()
        if name.startswith('base/') or name == 'snapshot.json'}
    actual = {str(path.relative_to(root)) for path in (root / 'base').rglob('*') if path.is_file()}
    if actual != {name for name in expected if name.startswith('base/')}:
        raise ValueError('Case evaluation base inventory changed')
    if root.is_symlink() or any(path.is_symlink() for path in root.rglob('*')):
        raise ValueError('Case memory must not link to shared or other case memory')
    verify_files({str(root / name): checksum for name, checksum in expected.items()})
    return manifest


def prepare(directory, memory):
    directory = Path(directory)
    spec = read(directory / 'spec.json')
    manifest = verify_source(spec)
    if manifest is None:
        return memory.prepare_first_launch(directory)
    transaction = directory / 'unattended/memory_first_launch'
    transaction.parent.mkdir(exist_ok=True)
    with lock(directory / 'unattended/memory_first_launch.lock'):
        journal_path = transaction / 'journal.json'
        if journal_path.exists():
            journal = read(journal_path)
            if journal.get('evaluation_policy_hash') != object_hash(spec[POLICY]):
                raise ValueError('Evaluation cannot reuse a shared-library launch transaction')
            if journal['status'] != 'committed':
                memory.finish_start_memory(directory, journal)
            verify_run(directory)
            return dict(status='already_frozen', evaluation=True)
        state = read(directory / 'state.json')
        reason = memory.first_launch_blocker(directory, state)
        if reason:
            raise ValueError('Evaluation binding requires an unused run: ' + reason)
        if transaction.exists():
            raise ValueError('Incomplete evaluation staging requires explicit reconciliation')
        transaction.mkdir()
        before = object_hash(state)
        native_binding = memory.start_memory_binding(directory)
        shutil.copytree(spec[POLICY]['snapshot_root'], transaction / 'next_memory')
        memory.storage.verify_snapshot(transaction / 'next_memory', manifest['snapshot'])
        verify_source(spec)
        if object_hash(read(directory / 'state.json')) != before or memory.start_memory_binding(directory) != native_binding:
            raise ValueError('Run changed during evaluation binding')
        started = time.time()
        identity = object_hash([before, spec[POLICY], started])
        receipt = dict(transaction_id=identity, frozen_at=started,
            evaluation_policy_hash=object_hash(spec[POLICY]),
            initial_index_sha256=manifest['snapshot']['initial_index_sha256'],
            refresh_policy='fixed_evaluation_source_no_shared_refresh', methods=manifest['methods'],
            usage_reset=False, mid_run_refresh=False)
        updated = copy.deepcopy(state)
        updated.update(memory_snapshot=manifest['snapshot'], memory_start_snapshot=receipt)
        updated.setdefault('events', []).append(dict(kind='evaluation_memory_bound', **receipt))
        save(transaction / 'state_before.json', state)
        save(transaction / 'state_after.json', updated)
        journal = dict(status='prepared', transaction_id=identity, binding=native_binding,
            before_state_hash=before, after_state_hash=object_hash(updated), started_at=started,
            evaluation_policy_hash=object_hash(spec[POLICY]))
        save(journal_path, journal)
        result = memory.finish_start_memory(directory, journal)
        verify_run(directory)
        return result


def retain_local(directory):
    directory = Path(directory)
    manifest = verify_run(directory)
    if manifest is None:
        return None
    source = directory / 'memory/changes'
    destination = directory / 'evaluation/changes'
    hashes = {str(path.relative_to(source)): digest(path) for path in source.rglob('*') if path.is_file()}
    if destination.exists():
        actual = {str(path.relative_to(destination)): digest(path) for path in destination.rglob('*') if path.is_file()}
        if actual != hashes:
            raise ValueError('Previously retained evaluation changes differ')
    else:
        shutil.copytree(source, destination)
    result = dict(status='retained_locally', published=False, evaluation=True,
        snapshot=manifest['snapshot'], changes=hashes, local_changes=str(destination),
        reason='Frozen evaluation forbids cross-case and shared-library publication')
    save(directory / 'memory_publication.json', result)
    return result


def validate_batch(plan, authorization, source):
    if authorization.get('mode') != MODE:
        return False
    contract = authorization['evaluation']
    verify_files(contract['files'])
    selection = read(contract['selection'])
    selected = selection['cases']
    from . import simple_ten
    grouped = simple_ten.validate(plan, selection)
    if plan.get(simple_ten.POLICY) != contract.get(simple_ten.POLICY):
        raise ValueError('Simple-ten authorization and batch binding differ')
    official = read(contract['official_splits'])
    rows = plan['cases']
    if len(rows) != 10 or [row['source_joint'] for row in rows] != [row['source_joint'] for row in selected]:
        raise ValueError('Evaluation must contain exactly the ten selected cases in order')
    if len({row['source_joint'] for row in rows}) != 10:
        raise ValueError('Duplicate evaluation case')
    if not grouped and sorted(row['source_split'] for row in rows) != ['mix_test'] * 5 + ['test'] * 5:
        raise ValueError('Evaluation requires five test and five mix_test cases')
    if any(path not in contract['files'] for path in (contract['selection'], contract['official_splits'])):
        raise ValueError('Evaluation selection and official splits must be hash-bound')
    for row, selected_row in zip(rows, selected):
        if row['source_split'] != selected_row['split'] or row['source_joint'] not in official[row['source_split']]:
            raise ValueError('Evaluation source split mismatch')
        verify_files(selected_row['source_hashes'])
        directory = Path(source) / 'runs' / row['run_name']
        spec = read(directory / 'spec.json')
        if spec.get(POLICY) != contract['memory'] or spec.get('GT_for_prediction') is not False:
            raise ValueError('Evaluation memory or GT isolation binding mismatch')
        verify_run(directory, allow_archived=True)
    return True
