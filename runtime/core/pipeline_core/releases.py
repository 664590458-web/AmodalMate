from pathlib import Path
import shutil
import time

from .storage import digest, lock, object_hash, read, save, verify_files


REQUIRED_GATES = ('regression', 'behavior_replay', 'structure', 'contracts', 'rollback_rehearsal')


class ReleaseStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.pointer = self.directory / 'active.json'

    def stage(self, source, baseline_sources, gates):
        if set(gates) != set(REQUIRED_GATES) or any(value is not True for value in gates.values()):
            raise ValueError('All independent acceptance gates must pass before staging')
        source = Path(source).resolve()
        if self.directory.is_relative_to(source):
            raise ValueError('Release storage must not be inside its own source tree')
        files = {}
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                raise ValueError('Release sources must not contain symlinks')
            if path.is_file() and '__pycache__' not in path.parts:
                files[str(path.relative_to(source))] = digest(path)
        if not files:
            raise ValueError('Empty release')
        if 'manifest.json' in files:
            raise ValueError('manifest.json is reserved for release metadata')
        record = dict(version='immutable_core_release_v1', files=files,
            baseline_sources=dict(baseline_sources), gates=dict(gates))
        identity = object_hash(record)
        destination = self.directory / 'versions' / identity
        with lock(self.directory / 'release.lock'):
            verify_files(baseline_sources)
            if destination.exists():
                self.verify(identity)
                return identity
            pending = self.directory / 'builds' / identity
            if pending.exists():
                raise ValueError('Interrupted build exists; inspect instead of overwriting')
            shutil.copytree(source, pending, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for name, checksum in files.items():
                if digest(pending / name) != checksum:
                    raise ValueError('Source changed during release staging')
            save(pending / 'manifest.json', record)
            destination.parent.mkdir(parents=True, exist_ok=True)
            pending.rename(destination)
            for path in destination.rglob('*'):
                if path.is_file():
                    path.chmod(0o444)
        return identity

    def verify(self, identity):
        if not isinstance(identity, str) or len(identity) != 64 or any(char not in '0123456789abcdef' for char in identity):
            raise ValueError('Invalid release identity')
        root = self.directory / 'versions' / identity
        record = read(root / 'manifest.json')
        if object_hash(record) != identity:
            raise ValueError('Release manifest changed')
        if set(record['gates']) != set(REQUIRED_GATES) or any(value is not True for value in record['gates'].values()):
            raise ValueError('Release gates are incomplete')
        for name, checksum in record['files'].items():
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or digest(path) != checksum:
                raise ValueError('Frozen release changed: ' + name)
        return record

    def _transaction(self, identity, boundary, *, action, expected_current, protected):
        with lock(self.directory / 'release.lock'), boundary():
            old = read(self.pointer) if self.pointer.exists() else None
            if old != expected_current:
                raise ValueError('Active release changed since authorization')
            manifest = self.verify(identity)
            verify_files(protected)
            if action == 'publish':
                verify_files(manifest['baseline_sources'])
            journal_path = self.directory / 'transaction.json'
            if journal_path.exists() and read(journal_path)['status'] != 'committed':
                raise RuntimeError('Interrupted publication must be reconciled first')
            next_pointer = dict(release=identity, previous=old, action=action)
            journal = dict(status='prepared', action=action, old=old, new=next_pointer,
                protected=dict(protected), at=time.time(), state_restoration=False, costs_reset=False)
            save(journal_path, journal)
            verify_files(protected)
            save(self.pointer, next_pointer)
            journal.update(status='committed', committed_at=time.time())
            save(journal_path, journal)
            save(self.directory / 'history' / (object_hash(journal) + '.json'), journal)
            return next_pointer

    def publish(self, identity, boundary, *, expected_current, protected):
        return self._transaction(identity, boundary, action='publish',
            expected_current=expected_current, protected=protected)

    def rollback(self, boundary, *, expected_current, protected):
        if not expected_current or not expected_current.get('previous'):
            raise ValueError('No verified previous release to restore')
        return self._transaction(expected_current['previous']['release'], boundary,
            action='rollback', expected_current=expected_current, protected=protected)

    def reconcile(self, boundary):
        with lock(self.directory / 'release.lock'), boundary():
            path = self.directory / 'transaction.json'
            journal = read(path)
            actual = read(self.pointer) if self.pointer.exists() else None
            if actual not in (journal['old'], journal['new']):
                raise RuntimeError('Unknown release pointer; refuse to guess or overwrite')
            verify_files(journal['protected'])
            if actual == journal['new']:
                self.verify(actual['release'])
                journal.update(status='committed', recovered=True, committed_at=time.time())
            elif journal['status'] == 'committed':
                raise RuntimeError('Committed publication no longer matches active release')
            else:
                journal.update(status='committed', recovered=True, aborted_before_switch=True)
            save(path, journal)
            save(self.directory / 'history' / (object_hash(journal) + '.json'), journal)
            return actual
