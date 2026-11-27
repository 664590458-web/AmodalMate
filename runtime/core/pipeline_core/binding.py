from pathlib import Path
import time

from .boundary import assert_unused
from .releases import ReleaseStore
from .storage import digest, lock, object_hash, read, save, verify_files


BINDING = 'core_runtime/binding.json'
PROTECTED = ('spec.json', 'release.json', 'inputs.json')


def release_record(release_root, *, run=None):
    release_root = Path(release_root).resolve()
    from . import example_release, trial_release
    if release_root.parent == example_release.store():
        return example_release.verify(release_root, run)
    if release_root.parent == trial_release.store():
        return trial_release.verify(release_root, run)
    store = ReleaseStore(release_root.parents[1])
    manifest = store.verify(release_root.name)
    if 'pipeline_core/__main__.py' not in manifest['files']:
        raise ValueError('Release is not an executable core package')
    return manifest


def bind_unused(directory, root, release_root, expected):
    directory, root, release_root = map(lambda value: Path(value).resolve(), (directory, root, release_root))
    if not directory.is_relative_to(root / 'runs'):
        raise ValueError('Run is outside the bound workspace')
    with lock(directory / 'runner.lock'), lock(directory / 'core_runtime/publication.lock'):
        state = assert_unused(directory)
        verify_files(expected)
        manifest = release_record(release_root, run=directory)
        verify_files(manifest['baseline_sources'])
        record = dict(version='consolidated_runtime_binding_v1', source_root=str(root),
            release_root=str(release_root), release=release_root.name,
            manifest_sha256=digest(release_root / 'manifest.json'),
            legacy_files={name: digest(directory / name) for name in PROTECTED},
            unused_state_hash=object_hash(state), created_at=time.time(),
            business_policy_changed=False, usage_reset=False)
        path = directory / BINDING
        if path.exists():
            prior = read(path)
            if prior['release'] != record['release'] or prior['legacy_files'] != record['legacy_files']:
                raise ValueError('Run is already bound to a different runtime')
            return prior
        journal = dict(status='prepared', before=None, after=record, protected=dict(expected))
        save(directory / 'core_runtime/publication.json', journal)
        verify_files(expected)
        save(path, record)
        journal.update(status='committed', finished_at=time.time())
        save(directory / 'core_runtime/publication.json', journal)
        return record


def verify_runtime_binding(directory, root, *, executing_root=None):
    directory, root = Path(directory), Path(root).resolve()
    record = read(directory / BINDING)
    release_root = Path(record['release_root']).resolve()
    if (record['version'] != 'consolidated_runtime_binding_v1' or record['source_root'] != str(root)
            or record['release'] != release_root.name or record['manifest_sha256'] != digest(release_root / 'manifest.json')):
        raise ValueError('Runtime binding changed')
    actual = Path(executing_root).resolve() if executing_root is not None else Path(__file__).resolve().parent.parent
    if actual != release_root:
        raise ValueError('Refuse mutable/unbound runtime: launch from the frozen release directory')
    release_record(release_root, run=directory)
    for name, checksum in record['legacy_files'].items():
        if digest(directory / name) != checksum:
            raise ValueError('Bound legacy contract changed: ' + name)
    verify_files(read(directory / 'release.json')['files'])
    return record


def reconcile_binding(directory):
    directory = Path(directory)
    with lock(directory / 'runner.lock'), lock(directory / 'core_runtime/publication.lock'):
        journal = read(directory / 'core_runtime/publication.json')
        verify_files(journal['protected'])
        path = directory / BINDING
        actual = read(path) if path.exists() else None
        if actual not in (journal['before'], journal['after']):
            raise ValueError('Unknown binding; do not overwrite it')
        if journal['status'] == 'committed' and actual != journal['after']:
            raise ValueError('Committed binding changed')
        if actual == journal['after']:
            release_record(actual['release_root'])
        journal.update(status='committed', recovered=True, aborted=actual == journal['before'])
        save(directory / 'core_runtime/publication.json', journal)
        return actual


def rollback_unused(directory, expected_binding):
    directory = Path(directory)
    with lock(directory / 'runner.lock'), lock(directory / 'core_runtime/publication.lock'):
        assert_unused(directory)
        path = directory / BINDING
        if read(path) != expected_binding:
            raise ValueError('Binding changed before rollback')
        for name, checksum in expected_binding['legacy_files'].items():
            if digest(directory / name) != checksum:
                raise ValueError('Legacy contract changed before rollback')
        from .boundary import protected_hashes
        protected = protected_hashes(directory)
        archive = directory / 'core_runtime/withdrawn' / (object_hash(expected_binding) + '.json')
        save(archive, dict(binding=expected_binding, protected=protected, at=time.time(),
            state_restored=False, usage_reset=False))
        path.unlink()
        verify_files(protected)
        return archive


class DispatchAuthorization:
    def __init__(self, path, root):
        self.path, self.root = Path(path), Path(root)
        self.checksum = digest(self.path)
        self.record = read(self.path)
        if self.record['mode'] not in ('canary', 'observe_five', 'frozen_test_ten'):
            raise ValueError('Only one-time canary or bounded observation is supported')
        maximum = {'canary': 1, 'observe_five': 5, 'frozen_test_ten': 10}[self.record['mode']]
        if self.record['mode'] == 'frozen_test_ten' and (len(self.record['cases']) != 10 or not self.record.get('evaluation')):
            raise ValueError('Frozen evaluation requires exactly ten explicitly bound cases')
        if not 0 < len(self.record['cases']) <= maximum or len(set(self.record['cases'])) != len(self.record['cases']):
            raise ValueError('One-time observation limit exceeded')

    def __call__(self, batch, row, state):
        if digest(self.path) != self.checksum or str(batch.resolve()) != self.record['batch']:
            raise ValueError('Dispatch authorization changed')
        if digest(batch / 'plan.json') != self.record['plan_sha256']:
            raise ValueError('Batch changed after authorization')
        for previous in state['cases']:
            expected = self.record.get('historical_rows', {}).get(previous['run_name'])
            if expected is not None and object_hash(previous) != expected:
                raise ValueError('Previously completed/held case changed')
        if row['run_name'] in self.record.get('historical_rows', {}):
            return False
        if row['run_name'] not in self.record['cases']:
            return False
        if self.record['mode'] == 'frozen_test_ten':
            from .evaluation_memory import validate_batch
            validate_batch(read(batch / 'plan.json'), self.record, self.root)
        if self.record['mode'] == 'observe_five':
            from .queue import outcome
            baseline = self.root / 'runs' / self.record['canary']
            if not outcome(baseline).get('completion'):
                raise ValueError('Canary has not completed final acceptance and delivery')
        binding = verify_runtime_binding(self.root / 'runs' / row['run_name'], self.root)
        if binding['release'] != self.record['release']:
            raise ValueError('Dispatch/runtime versions disagree')
        return True
