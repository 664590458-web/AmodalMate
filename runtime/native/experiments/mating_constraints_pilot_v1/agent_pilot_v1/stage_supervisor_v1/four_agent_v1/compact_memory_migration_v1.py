import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil

from common import HERE, ROLES, digest, object_hash, read
from method_memory_store_v1 import MethodLibrary
from compact_memory_store_v1 import Library, atomic_json, available, current_record


MASTER = HERE / 'method_memory_v1'


def inventory(root):
    source = MethodLibrary(root)
    rows = []
    programs = set()
    for key, row in sorted(source.index()['entries'].items()):
        record = source.record(row['ref'])
        relative = record.get('program_relative')
        if relative:
            source_path = source.path(relative)
            if object_hash(source_path.read_text()) != record['program_hash']:
                raise ValueError('Legacy program checksum mismatch')
            programs.add(relative)
        rows.append(dict(key=key, old_path=row['path'], old_content_hash=row['content_hash'],
            new_path=f"{record['owner']}/records/{record['id']}.json",
            program_sha256=digest(source.path(relative)) if relative else None,
            links=record.get('links', [])))
    return dict(read_only=True, master_revision=source.revision(), methods=len(rows),
        unique_programs=len(programs), links=sum(len(row['links']) for row in rows), mappings=rows)


def audit(root):
    library = Library(root)
    index = library.index()
    programs, links, roles = set(), 0, {role: 0 for role in ROLES}
    for key, row in index['entries'].items():
        record = library.record(row['ref'])
        library._validate_program(record)
        if record.get('program_relative'):
            programs.add(record['program_relative'])
        links += len(record['links'])
        roles[record['owner']] += 1
    forbidden = [str(path.relative_to(root)) for path in Path(root).rglob('*')
        if path.name in ('head.json', 'cache', 'indexes', 'manifests', 'cases', 'portable_v1', 'structured_v1')]
    if forbidden:
        raise ValueError('Historical objects present: ' + str(forbidden))
    return dict(methods=len(index['entries']), program_files=len(programs), links=links, roles=roles,
        index_bytes=(Path(root) / 'index.json').stat().st_size, no_case_objects=True,
        total_bytes=sum(path.stat().st_size for path in Path(root).rglob('*') if path.is_file()))


def build(source_root, destination, expected_revision=None):
    source = MethodLibrary(source_root)
    if expected_revision and source.revision() != expected_revision:
        raise ValueError('Master changed after read-only inventory')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Migration staging directory already exists')
    target = Library(destination)
    target.initialize()
    records, programs = [], {}
    index = source.index()
    for key, row in index['entries'].items():
        record = source.record(row['ref'])
        if record.get('program_relative'):
            code = source.path(record['program_relative']).read_text()
            record['program_relative'] = f"{record['owner']}/programs/{record['program_hash']}.py"
            programs[record['program_relative']] = code
        aliases = [old_key.split(':', 1)[1] for old_key, target_key in index['aliases'].items() if target_key == key]
        if aliases:
            record['aliases'] = aliases
        records.append(current_record(record))
    with target.locked():
        target._write(records, programs)
    result = audit(destination)
    verify_conversion(source, target)
    result.update(old_ids_resolve=True, code_bytes_unchanged=True, canonical_fields_preserved=True)
    return result


def verify_conversion(source, target):
    index = source.index()
    if set(index['entries']) != set(target.index()['entries']):
        raise ValueError('Migration method identities differ')
    for key, row in index['entries'].items():
        old = source.record(row['ref'])
        new = target.record(row['ref'])
        expected = current_record(old)
        if old.get('program_relative'):
            expected['program_relative'] = new['program_relative']
            if digest(source.path(old['program_relative'])) != digest(target.path(new['program_relative'])):
                raise ValueError('Program bytes changed during migration')
        if new.get('aliases'):
            expected['aliases'] = new['aliases']
        if expected != new:
            raise ValueError('Method content lost during migration: ' + key)


def exchange(left, right):
    function = ctypes.CDLL(None, use_errno=True).renameat2
    result = function(-100, str(left).encode(), -100, str(right).encode(), 2)
    if result:
        code = ctypes.get_errno()
        raise OSError(code, 'Atomic directory exchange failed')
    descriptor = os.open(Path(left).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def apply(master, staging, expected_revision):
    master, staging = Path(master), Path(staging)
    if master.parent != staging.parent or not available(staging):
        raise ValueError('Verified sibling staging library required')
    with (master / 'publish.lock').open('a') as publication:
        fcntl.flock(publication, fcntl.LOCK_EX)
        source = MethodLibrary(master)
        with source.locked():
            if source.revision() != expected_revision:
                raise ValueError('Master changed before atomic migration')
            result = audit(staging)
            verify_conversion(source, Library(staging))
            exchange(master, staging)
            try:
                audit(master)
            except BaseException:
                exchange(master, staging)
                raise
    shutil.rmtree(staging)
    return dict(result, switched=True, old_master_removed=True)


def main():
    parser = argparse.ArgumentParser(description='Explicit current-only v1 memory migration; no generation')
    parser.add_argument('--master', type=Path, default=MASTER)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    checklist = inventory(args.master)
    atomic_json(args.report / 'migration_inventory_final.json', checklist)
    (args.report / 'migration_inventory_final.json').chmod(0o444)
    result = build(args.master, args.staging, checklist['master_revision'])
    atomic_json(args.report / 'migration_preview.json', result)
    if args.apply:
        result = apply(args.master, args.staging, checklist['master_revision'])
        atomic_json(args.report / 'migration_result.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
