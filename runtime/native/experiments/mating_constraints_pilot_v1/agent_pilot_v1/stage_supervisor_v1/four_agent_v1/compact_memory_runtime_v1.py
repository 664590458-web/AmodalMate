from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import threading
import time
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save
from knowledge import routing, store as historical
from knowledge.schema import identity
import method_memory_v1 as previous
import memory_store
import roundoff_review_v1
import runtime
import compact_memory_store_v1 as storage


POLICY = 'compact_method_memory_v1'
FILES = ('compact_memory_store_v1.py', 'compact_memory_query_v1.py', 'compact_memory_runtime_v1.py')
MASTER = HERE / 'method_memory_v1'
LOCAL = threading.local()
OLD_LIBRARY = historical.Library
OLD_AVAILABLE = historical.available
OLD_SNAPSHOT = historical.frozen_snapshot
OLD_VERIFY = historical.verify_snapshot
OLD_ROLE = memory_store.RoleMemory
OLD_METHOD_AVAILABLE = previous.available
OLD_RMTREE = shutil.rmtree
INSTRUCTIONS = '''Current-only method memory, still four-role v1. This overrides older instructions
requiring a new candidate for every changed definition or appending historical cases. An explicit
method_ref updates that same method ID; omit it for a distinct approach. Do not merge approaches just
because their tags match. Stable links use {owner,id}; read_method returns the current method and its
checksum. An optional old method_version is a current-content check, never a historical address;
reread after a stale checksum error. Changed code, steps or applicability require fresh validation.
Failure lessons survive updates. No historical cases, workspaces, library history or query-result
cache is needed. The run sees an immutable starting snapshot plus its own changes, not live changes
from other runs. Before its first actual scheduler launch, an unused queued run refreshes that snapshot
from the current shared library. Started runs and recovery attempts retain their frozen snapshot.
Publication merges changes only; substantive conflicts become unverified candidates.
References, warnings and prior summaries never grant execution, B/GT access or acceptance. Repeated
reading is not experimental progress. Check applicability against current authorized evidence.'''


def binding():
    return dict(version=POLICY, workflow_version='v1', schema=storage.SCHEMA,
        sources={name: digest(HERE / name) for name in FILES}, instructions_sha256=object_hash(INSTRUCTIONS),
        query_cache=False, shared_history=False, cases=False, changes_only_publication=True)


def library(root, *args, **kwargs):
    return (storage.Library if storage.available(root) else OLD_LIBRARY)(root, *args, **kwargs)


def available(root):
    return storage.available(root) or OLD_AVAILABLE(root)


def snapshot(root):
    return storage.frozen_snapshot(root) if storage.available(root) else OLD_SNAPSHOT(root)


def verify_snapshot(root, value):
    if value and value.get('schema') == storage.SCHEMA:
        return storage.verify_snapshot(root, value)
    return OLD_VERIFY(root, value)


def role_memory(root, owner):
    return (storage.RoleMemory if storage.available(root) else OLD_ROLE)(root, owner)


def remove_snapshot_tree(path, *args, **kwargs):
    path = Path(path)
    marker = path / 'snapshot.json'
    base = path / 'base'
    if marker.is_file() and read(marker).get('schema') == storage.SCHEMA and base.is_dir():
        if base.is_symlink() or path.is_symlink():
            raise PermissionError('Cannot prune a linked method snapshot')
        for directory in [base, *base.rglob('*')]:
            if directory.is_symlink():
                raise PermissionError('Cannot prune linked method objects')
            if directory.is_dir():
                directory.chmod(0o755)
    return OLD_RMTREE(path, *args, **kwargs)


def compact_delivery(original, *args, **kwargs):
    with patch.object(shutil, 'rmtree', remove_snapshot_tree):
        return original(*args, **kwargs)


@contextmanager
def scope():
    with previous.BRIDGE_LOCK:
        if getattr(LOCAL, 'active', False):
            yield
            return
        LOCAL.active = True
        try:
            import artifact_retention_v1 as retention
            original_compact = retention.compact
            with ExitStack() as stack:
                for module, name, value in (
                    (retention, 'compact', lambda *args, **kwargs: compact_delivery(original_compact, *args, **kwargs)),
                    (retention, 'export_library', storage.export_library),
                    (historical, 'Library', library), (historical, 'available', available),
                    (historical, 'frozen_snapshot', snapshot), (historical, 'verify_snapshot', verify_snapshot),
                    (routing, 'Library', library), (routing, 'available', available),
                    (memory_store, 'RoleMemory', role_memory), (runtime, 'RoleMemory', role_memory),
                    (previous, 'available', lambda root: storage.available(root) or OLD_METHOD_AVAILABLE(root)),
                    (previous, 'export_library', storage.export_library),
                    (roundoff_review_v1, 'initialize_methods', initialize_methods)):
                    stack.enter_context(patch.object(module, name, value))
                yield
        finally:
            LOCAL.active = False


def initialize_methods(initializer, *args, keep_debug=False, **kwargs):
    if not storage.available(MASTER):
        raise ValueError('Explicit current-only master migration required before new runs')
    import run
    original_copy = run.copy_tree

    def copy_current(source, destination):
        if Path(source).resolve() != (HERE / 'memory').resolve():
            return original_copy(source, destination)
        storage.snapshot_from(storage.Library(MASTER), destination)
        for role in ROLES:
            save(Path(destination) / role / 'catalog.json', dict(methods=[]))

    with scope(), patch.object(run, 'copy_tree', copy_current), patch.object(run, 'migrate', lambda root: None):
        directory = Path(previous.initialize_shape_review(initializer, *args, keep_debug=keep_debug, **kwargs))
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('transactions') or state.get('attempts') or POLICY in spec:
        raise ValueError('Current-only memory initializes fresh runs only')
    if not storage.available(directory / 'memory'):
        raise ValueError('Initializer did not create an isolated current-only snapshot')
    spec[previous.POLICY] = previous.policy_binding()
    spec[POLICY] = binding()
    state.update(spec_hash=object_hash(spec), memory_snapshot=storage.frozen_snapshot(directory / 'memory'))
    storage.verify_snapshot(directory / 'memory', state['memory_snapshot'])
    release['files'].update({str(HERE / name): digest(HERE / name) for name in (*previous.FILES, *FILES)})
    release['role_catalogs'] = {}
    for role in ROLES:
        path = directory / 'memory' / role / 'catalog.json'
        if path.exists():
            path.unlink()
            path.parent.rmdir()
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory


def verify(directory):
    directory = Path(directory)
    spec = read(directory / 'spec.json')
    if spec.get(POLICY) != binding():
        raise ValueError('New current-only memory binding required; no silent historical upgrade')
    if not storage.available(directory / 'memory'):
        raise ValueError('Current-only runtime memory missing')
    storage.verify_snapshot(directory / 'memory', read(directory / 'state.json')['memory_snapshot'])


def first_launch_blocker(directory, state):
    if state.get('status') != 'active':
        return 'not_active'
    if state.get('memory_start_snapshot'):
        return 'already_frozen_at_launch'
    for key in ('attempts', 'transactions', 'diagnostics', 'retrievals', 'experiences',
            'method_execution_bindings', 'regions', 'handoffs'):
        if state.get(key):
            return 'prior_' + key
    if any(state.get('current', {}).values()) or any(state.get('histories', {}).values()):
        return 'prior_artifacts_or_conversation'
    for path in directory.glob('agents/*/api_ledger.json'):
        if read(path):
            return 'prior_api_usage'
    activity = directory / 'unattended/active_clock.json'
    if activity.exists():
        value = read(activity)
        if value.get('sessions') or value.get('elapsed_seconds', 0) or value.get('active'):
            return 'prior_active_time'
    changes = read(directory / 'memory/changes/index.json')
    if changes['entries'] or changes.get('aliases'):
        return 'local_memory_changes'
    return None


def start_memory_binding(directory):
    return {name: digest(directory / name) for name in ('spec.json', 'release.json', 'inputs.json')}


def move_start_memory(source, destination):
    os.replace(source, destination)
    for parent in {source.parent, destination.parent}:
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def finish_start_memory(directory, journal):
    transaction = directory / 'unattended/memory_first_launch'
    before, after = read(transaction / 'state_before.json'), read(transaction / 'state_after.json')
    if (object_hash(before) != journal['before_state_hash']
            or object_hash(after) != journal['after_state_hash']
            or start_memory_binding(directory) != journal['binding']):
        raise ValueError('First-launch memory transaction binding changed')
    actual = read(directory / 'state.json')
    if object_hash(actual) not in (journal['before_state_hash'], journal['after_state_hash']):
        raise ValueError('State advanced during unfinished memory refresh; preserve it for reconciliation')
    current, previous, staged = directory / 'memory', transaction / 'previous_memory', transaction / 'next_memory'
    if not previous.exists():
        if not current.exists() or not staged.exists():
            raise ValueError('Incomplete first-launch memory transaction layout')
        storage.verify_snapshot(current, before['memory_snapshot'])
        storage.verify_snapshot(staged, after['memory_snapshot'])
        move_start_memory(current, previous)
    if staged.exists():
        if current.exists():
            raise ValueError('Ambiguous memory replacement; never overwrite an unexpected tree')
        storage.verify_snapshot(staged, after['memory_snapshot'])
        move_start_memory(staged, current)
    storage.verify_snapshot(current, after['memory_snapshot'])
    if actual != after:
        storage.atomic_json(directory / 'state.json', after)
    journal.update(status='committed', finished_at=time.time())
    storage.atomic_json(transaction / 'journal.json', journal)
    return dict(status='refreshed', **after['memory_start_snapshot'])


def prepare_first_launch(directory):
    directory = Path(directory)
    spec = read(directory / 'spec.json')
    if POLICY not in spec:
        return dict(status='not_applicable')
    if spec[POLICY] != binding():
        raise ValueError('First-launch memory refresh requires the explicitly bound runtime')
    if any(path.is_symlink() for path in (directory, directory / 'memory', directory / 'unattended')):
        raise ValueError('First-launch memory must stay in the run directory')
    transaction = directory / 'unattended/memory_first_launch'
    if transaction.is_symlink() or any((transaction / name).is_symlink()
            for name in ('next_memory', 'previous_memory', 'journal.json')):
        raise ValueError('First-launch memory transaction cannot use linked paths')
    directory.joinpath('unattended').mkdir(exist_ok=True)
    with (directory / 'unattended/memory_first_launch.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal_path = transaction / 'journal.json'
        if journal_path.exists():
            journal = read(journal_path)
            if journal['status'] == 'committed':
                state = read(directory / 'state.json')
                if state.get('memory_start_snapshot', {}).get('transaction_id') != journal['transaction_id']:
                    raise ValueError('Committed first-launch memory seal is missing')
                storage.verify_snapshot(directory / 'memory', state['memory_snapshot'])
                return dict(status='already_frozen', **state['memory_start_snapshot'])
            if journal['status'] != 'prepared':
                raise ValueError('Unrecognized first-launch memory transaction')
            return finish_start_memory(directory, journal)
        state = read(directory / 'state.json')
        reason = first_launch_blocker(directory, state)
        if reason:
            return dict(status='preserved', reason=reason)
        storage.verify_snapshot(directory / 'memory', state['memory_snapshot'])
        if transaction.exists():
            if (transaction / 'previous_memory').exists():
                raise ValueError('Memory backup without a journal requires reconciliation')
            for path in list(transaction.iterdir()):
                if path.is_dir():
                    remove_snapshot_tree(path)
                else:
                    path.unlink()
        transaction.mkdir(exist_ok=True)
        before_hash = object_hash(state)
        binding_before = start_memory_binding(directory)
        started = time.time()
        source = storage.Library(MASTER)
        with source.locked():
            shared = source.index()
            options = dict(run_name=directory.name) if (source.root / 'organization_policy.json').exists() else {}
            refreshed = storage.snapshot_from(source, transaction / 'next_memory', **options)
            source_revision = object_hash(shared)
        storage.verify_snapshot(transaction / 'next_memory', refreshed)
        if object_hash(read(directory / 'state.json')) != before_hash or start_memory_binding(directory) != binding_before:
            raise ValueError('Run changed while preparing first-launch memory; nothing replaced')
        old_entries = read(directory / 'memory/base/index.json')['entries']
        new_entries = read(transaction / 'next_memory/base/index.json')['entries']
        if set(new_entries) != set(shared['entries']) or any(new_entries[key]['content_hash'] !=
                shared['entries'][key]['content_hash'] for key in new_entries):
            raise ValueError('Prepared snapshot differs from the shared library revision')
        transaction_id = object_hash([before_hash, source_revision, started])
        receipt = dict(transaction_id=transaction_id, frozen_at=started, source_revision=source_revision,
            previous_methods=len(old_entries), methods=len(new_entries),
            added_methods=len(set(new_entries) - set(old_entries)),
            updated_methods=sum(old_entries[key]['content_hash'] != new_entries[key]['content_hash']
                for key in set(old_entries) & set(new_entries)),
            removed_methods=len(set(old_entries) - set(new_entries)),
            initial_index_sha256=refreshed['initial_index_sha256'],
            preparation_seconds=time.time() - started, refresh_policy='once_before_first_actual_launch',
            usage_reset=False, mid_run_refresh=False)
        updated = copy.deepcopy(state)
        updated.update(memory_snapshot=refreshed, memory_start_snapshot=receipt)
        updated.setdefault('events', []).append(dict(kind='memory_snapshot_frozen_at_first_launch', **receipt))
        storage.atomic_json(transaction / 'state_before.json', state)
        storage.atomic_json(transaction / 'state_after.json', updated)
        journal = dict(status='prepared', transaction_id=transaction_id, binding=binding_before,
            before_state_hash=before_hash, after_state_hash=object_hash(updated), started_at=started)
        storage.atomic_json(journal_path, journal)
        return finish_start_memory(directory, journal)


class MemoryMixin:
    def __init__(self, directory):
        verify(directory)
        with scope():
            super().__init__(directory)

    def memory(self, role):
        return storage.RoleMemory(self.memory_root, role, self.verify_execution, self.observe_execution)

    def observe_execution(self, role, ref, evidence):
        if evidence.get('hard_pass') is not True or evidence.get('geometry_reasoning'):
            return
        attempt = next((row for row in self.state.data['attempts'] if row['id'] == evidence.get('attempt')), None)
        if attempt is None or not attempt.get('receipt', {}).get('hard_pass'):
            return
        record = self.memory(role).lookup(ref)
        value = dict(owner=role, id=record['id'], definition_hash=object_hash(storage.definition(record)),
            attempt_id=attempt['id'])
        bindings = self.state.data.setdefault('method_execution_bindings', [])
        if value not in bindings:
            bindings.append(value)

    def current_executions(self, role, ref):
        record = self.memory(role).lookup(ref)
        fingerprint = object_hash(storage.definition(record))
        return {row['attempt_id'] for row in self.state.data.get('method_execution_bindings', [])
            if row['owner'] == role and row['id'] == record['id'] and row['definition_hash'] == fingerprint}

    def verify_execution(self, role, ref, receipts, completed):
        if completed and self.state.data['status'] != 'complete':
            return False
        identifiers = self.current_executions(role, ref)
        attempts = {row['id']: row for row in self.state.data['attempts']}
        return bool(identifiers) and all(any(attempts.get(key, {}).get('status') == 'accepted'
            and attempts[key].get('receipt') == receipt for key in identifiers) for receipt in receipts)

    def certifiable_experience(self, experience):
        return super().certifiable_experience(experience) and bool(self.current_executions(
            experience['owner'], storage.stable_ref(experience)) & set(experience['evidence_ids']))

    def snapshot(self, role):
        with scope():
            messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages

    def execute(self, role, action, args):
        with scope():
            return super().execute(role, action, args)

    def publish_experience(self):
        result = storage.Library(MASTER).publish_from(storage.Library(self.memory_root))
        save(self.state.directory / 'memory_publication.json', result)
        return result

    def live(self):
        with scope():
            return super().live()

    def finalize(self):
        with scope():
            return super().finalize()
