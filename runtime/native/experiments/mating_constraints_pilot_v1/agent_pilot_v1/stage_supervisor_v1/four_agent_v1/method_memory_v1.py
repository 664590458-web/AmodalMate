import copy
import fcntl
from pathlib import Path
import threading
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
from knowledge.schema import identity
from knowledge.store import frozen_snapshot
import memory_store
from method_memory_migration_v1 import MASTER, audit
from method_memory_store_v1 import MethodLibrary, MethodRoleMemory, available, export_library
from trellis_shape_review_v1 import Controller as ShapeController, initialize_shape_review


POLICY = 'method_memory_v1'
FILES = ('method_memory_store_v1.py', 'method_memory_migration_v1.py', 'method_memory_v1.py',
    'run_method_memory_v1.py', 'ops/launch_method_memory_v1.py', 'ops/confirmed_method_memory_v1.py',
    'ops/migrate_method_memory_v1.py', 'protocols/method_memory_v1.md')
BRIDGE_LOCK = threading.RLock()
INSTRUCTIONS = '''Method-only experience memory, still four-role v1. This policy supersedes historical memory instructions about cases, case_offset, case_ids, case evidence pagination and automatic case appends. The library stores methods, programs, applicability, failure lessons and method-level validation summaries only. Do not create historical case records or open old workspaces to use a method. retrieve_methods, read_method(ref), typed links and lookup_issue remain available. Reuse a method_ref only for an unchanged definition; changed conditions or code create a new candidate. Method_feedback uses current runtime evidence, not a persistent library case. Current attempts, independent receipts and review are still required; removal of historical cases never relaxes acceptance. Library summaries describe observed outcomes and scope, not success counts or proof of universal recovery. Do not infer absence of failure from a prior completed run. No self-authored certification.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', method_only=True,
        historical_case_storage=False, current_execution_checks=True,
        instructions_sha256=object_hash(INSTRUCTIONS))


class MethodStateMixin:
    def commit(self):
        for experience in self.data.get('experiences', []):
            experience.pop('case_ids', None)
        return super().commit()


class Controller(ShapeController):
    def __init__(self, directory):
        directory = Path(directory)
        if read(directory / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Method memory requires a new explicitly initialized run')
        if not available(directory / 'memory'):
            raise ValueError('Method-only run snapshot required')
        super().__init__(directory)
        self.state.__class__ = type('MethodState', (MethodStateMixin, self.state.__class__), {})
        self._method_execution = {}

    def observe_execution(self, role, ref, evidence):
        if evidence.get('hard_pass') is not True or evidence.get('geometry_reasoning'):
            return
        attempt = next((row for row in self.state.data['attempts'] if row['id'] == evidence.get('attempt')), None)
        if attempt is not None and attempt.get('receipt', {}).get('hard_pass'):
            self._method_execution.setdefault(identity(ref), set()).add(attempt['id'])

    def verify_execution(self, role, ref, receipts, completed):
        if completed and self.state.data['status'] != 'complete':
            return False
        identifiers = set(self._method_execution.get(identity(ref), set()))
        for experience in self.state.data.get('experiences', []):
            if (experience['owner'] == role and experience['id'] == ref['id']
                    and experience.get('execution_backed') and not experience.get('geometry_reasoning')):
                identifiers.update(experience['evidence_ids'])
        attempts = {row['id']: row for row in self.state.data['attempts']}
        return bool(identifiers) and all(any(attempts.get(key, {}).get('status') == 'accepted'
            and attempts[key].get('receipt') == receipt for key in identifiers) for receipt in receipts)

    def memory(self, role):
        return MethodRoleMemory(self.memory_root, role, self.verify_execution, self.observe_execution)

    def snapshot(self, role):
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages

    def execute(self, role, action, args):
        if action == 'read_method' and 'case_offset' in args:
            raise ValueError('Method-only memory has no historical case pagination; use id or ref')
        original = memory_store.RoleMemory
        def memory_factory(root, owner):
            if Path(root).resolve() == self.memory_root.resolve():
                return self.memory(owner)
            return original(root, owner)
        with BRIDGE_LOCK, patch.object(memory_store, 'RoleMemory', memory_factory):
            try:
                return super().execute(role, action, args)
            finally:
                self.state.commit()

    def publish_experience(self):
        if not available(MASTER):
            raise ValueError('Method master has not been explicitly migrated')
        with (MASTER / 'publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = MethodLibrary(MASTER).publish_from(MethodLibrary(self.memory_root))
            save(self.state.directory / 'memory_publication.json', result)
            if not result['published']:
                raise ValueError('Method publication conflict; keep runtime files for resolution')
            export_library(MASTER, MASTER / 'portable_v1')

    def live(self):
        import artifact_retention_v1
        with BRIDGE_LOCK, patch.object(artifact_retention_v1, 'export_library', export_library):
            return super().live()


def initialize_methods(initializer, *args, keep_debug=False, **kwargs):
    if not available(MASTER):
        raise ValueError('Preview and apply ops/migrate_method_memory_v1.py before new runs')
    import run
    original_copy = run.copy_tree
    def copy_current(source, destination):
        source = MASTER if Path(source).resolve() == (HERE / 'memory').resolve() else source
        return original_copy(source, destination)
    with BRIDGE_LOCK, patch.object(run, 'copy_tree', copy_current), patch.object(run, 'migrate', lambda root: None):
        directory = Path(initialize_shape_review(initializer, *args, keep_debug=keep_debug, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('transactions') or state.get('attempts') or POLICY in spec:
        raise ValueError('New runs only; no historical run migration')
    audit(directory / 'memory')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    state['memory_snapshot'] = frozen_snapshot(directory / 'memory')
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
