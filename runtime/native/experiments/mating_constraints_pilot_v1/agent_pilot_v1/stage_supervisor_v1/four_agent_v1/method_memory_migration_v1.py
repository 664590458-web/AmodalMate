import copy
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from common import HERE, ROLES, digest, object_hash, read, save
from knowledge.schema import identity
from knowledge.store import Library as HistoricalLibrary
from method_memory_store_v1 import (LEVELS, LEVEL_ALIASES, MethodLibrary, available,
    assert_method_only, clean_record, empty_summary, export_library)


MASTER = HERE / 'method_memory_v1'


def convert(record, source, index):
    summary = empty_summary()
    old_level = record.get('maturity', 'provisional')
    level = LEVEL_ALIASES.get(old_level, old_level)
    if level in LEVELS:
        summary['level'] = level
    else:
        summary['historical_labels'] = [old_level]
    summary['profiles'] = sorted(set(record.get('validation_profiles', [])))
    checked_failure = bool(record.get('failures'))
    checked_success = False
    geometry_example = record.get('evidence', {}).get('geometry_reasoning') is True
    for case_id in record.get('case_ids', []):
        case = read(source.path(index['cases'][case_id]))
        if case['method_ref']['owner'] != record['owner'] or case['method_ref']['id'] != record['id']:
            raise ValueError('Historical method evidence binding mismatch')
        evidence = case.get('evidence', {})
        checked_failure |= evidence.get('hard_pass') is False
        checked_success |= evidence.get('hard_pass') is True
        geometry_example |= evidence.get('geometry_reasoning') is True
    if checked_failure:
        summary['observed_outcomes'].append('checks_failed')
        summary['failure_lessons'].append('Independent checks have failed for this method; verify applicability on current inputs.')
    if checked_success:
        summary['observed_outcomes'].append('checks_passed')
    if not summary['observed_outcomes']:
        summary['observed_outcomes'].append('unverified')
    converted = copy.deepcopy(record)
    converted['validation_summary'] = summary
    if geometry_example:
        converted['geometry_reasoning_example'] = True
        summary['level'] = 'provisional'
    return clean_record(converted)


def inspect(source_root):
    source = HistoricalLibrary(source_root)
    index = source.index()
    records = [convert(source.record(meta['ref'], index=index), source, index) for meta in index['entries'].values()]
    programs = {}
    for record in records:
        if record.get('program_relative'):
            path = source.path(record['program_relative'])
            if object_hash(path.read_text()) != record['program_hash']:
                raise ValueError('Historical method program checksum mismatch')
            record['code_sha256'] = digest(path)
            programs[record['program_relative']] = digest(path)
    report = dict(source_revision=source.revision(), method_count=len(records),
        roles={role: sum(row['owner'] == role for row in records) for role in ROLES},
        program_count=len(programs), program_bytes=sum(source.path(path).stat().st_size for path in programs),
        old_case_objects_not_imported=len(index.get('cases', {})),
        source_and_frozen_runs_modified=False, method_only=True,
        methods=[dict(owner=row['owner'], id=row['id'], method_version=row['method_version']) for row in records],
        programs=programs)
    return records, index['aliases'], report


def migrate(source_root=HERE / 'memory', destination=MASTER, expected_revision=None):
    source_root, destination = Path(source_root), Path(destination)
    if source_root.resolve() == destination.resolve() or not destination.resolve().is_relative_to(HERE):
        raise ValueError('Migration requires a separate project-local method master')
    lock_path = destination.parent / (destination.name + '.migration.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            if not available(destination):
                raise ValueError('Refusing to replace an existing non-method library')
            return read(destination / 'migration_summary.json')
        with (source_root / 'publish.lock').open('a') as source_lock:
            fcntl.flock(source_lock, fcntl.LOCK_EX)
            records, aliases, report = inspect(source_root)
            if expected_revision and report['source_revision'] != expected_revision:
                raise ValueError('Source changed after migration preview')
            with tempfile.TemporaryDirectory(prefix='method_memory_migration_', dir=HERE) as temporary:
                staging = Path(temporary) / 'library'
                library = MethodLibrary(staging)
                library.initialize()
                entries = {}
                for record in records:
                    assert_method_only(record)
                    if record.get('program_relative'):
                        source = source_root / 'structured_v1' / record['program_relative']
                        target = library.path(record['program_relative'])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                        if digest(target) != report['programs'][record['program_relative']]:
                            raise ValueError('Copied method program changed')
                    entries[identity(record)] = library.meta(record)
                with library.locked():
                    library.commit(entries, aliases)
                for role in ROLES:
                    save(staging / role / 'catalog.json', dict(methods=[row for row in records if row['owner'] == role],
                        compatibility_snapshot_only=True))
                report['revision'] = library.revision()
                save(staging / 'migration_summary.json', report)
                export_library(staging, staging / 'portable_v1')
                audit(staging)
                os.replace(staging, destination)
    return report


def audit(root):
    root = Path(root)
    library = MethodLibrary(root)
    index = library.index()
    assert_method_only(index)
    for folder in ('cases', 'originals'):
        if (library.directory / folder).exists():
            raise ValueError('Historical case directory in method-only library')
    programs = set()
    for meta in index['entries'].values():
        record = library.record(meta['ref'])
        assert_method_only(record)
        if record.get('program_relative'):
            path = library.path(record['program_relative'])
            if object_hash(path.read_text()) != record['program_hash'] or digest(path) != record['code_sha256']:
                raise ValueError('Method program checksum mismatch')
            programs.add(record['program_relative'])
    for path in library.directory.rglob('*.json'):
        assert_method_only(read(path))
    return dict(methods=len(index['entries']), programs=len(programs), revision=library.revision(),
        case_objects=0, case_references=0, method_only=True)
