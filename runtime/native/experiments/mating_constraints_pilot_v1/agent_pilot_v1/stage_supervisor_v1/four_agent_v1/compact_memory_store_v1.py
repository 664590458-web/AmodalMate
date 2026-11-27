import copy
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading

from common import ROLES, digest, object_hash, read
from knowledge.schema import RELATIONS, identity, metadata, normalize, reference
from method_memory_store_v1 import (MethodRoleMemory, clean_record,
    empty_summary, merge_summary, assert_method_only)
from compact_memory_query_v1 import build_catalog, query


SCHEMA = 'current_methods_v1'
EDIT_FIELDS = {'owner', 'stages', 'description', 'conditions', 'exclusions', 'tags', 'procedure',
    'attachment_type', 'issue_codes', 'record_kind', 'links', 'method_ref'}
EXTRA_FIELDS = {'conflict_of', 'needs_consolidation', 'aliases'}
MUTABLE = {'validation_summary', 'maturity', 'method_version', 'validation_limitation',
    'strict_assembly_certified'}


def stable_ref(record):
    identity(record)
    return {name: record[name] for name in ('owner', 'id')}


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.writing-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode())


def available(root):
    root = Path(root)
    path = root / ('changes/index.json' if (root / 'base/index.json').is_file() else 'index.json')
    return path.is_file() and read(path).get('schema') == SCHEMA


def current_record(record):
    result = clean_record(record)
    result.update({key: copy.deepcopy(record[key]) for key in EXTRA_FIELDS if key in record})
    result['links'] = [dict(relation=link['relation'], target=stable_ref(link['target']))
        for link in result.get('links', [])]
    if result.get('record_kind') in ('warning', 'policy'):
        result['executable'] = False
    assert_method_only(result)
    identity(result)
    return result


def definition(record):
    return {key: value for key, value in record.items() if key not in MUTABLE}


def stamp(record):
    record = current_record(record)
    record['method_version'] = object_hash({key: value for key, value in record.items() if key != 'method_version'})
    return record


def invalidate(record):
    summary = copy.deepcopy(record['validation_summary'])
    if summary['level'] != 'provisional':
        summary['historical_labels'] = sorted(set(summary['historical_labels']) |
            {'Earlier definition validated; changed definition requires fresh execution checks.'})
    summary.update(level='provisional', profiles=[])
    return current_record(dict(record, validation_summary=summary))


def build_index(entries, aliases=None, external=None):
    postings = {name: {} for name in ('owner', 'stage', 'issue', 'tag', 'token', 'attachment')}
    targets = dict(external or {}, **entries)
    for key, entry in sorted(entries.items()):
        if identity(entry) != key:
            raise ValueError('Incorrect method identity')
        attributes = dict(owner=[entry['owner']], stage=entry.get('stages') or ['*'],
            issue=entry['issue_codes'], tag=entry['tags'],
            token=sorted(set(entry['label_tokens'] + entry['prose_tokens'])),
            attachment=[entry.get('attachment_type') or '*'])
        for name, values in attributes.items():
            for value in values:
                postings[name].setdefault(value, []).append(key)
        for link in entry.get('links', []):
            if set(link) != {'relation', 'target'} or link['relation'] not in RELATIONS:
                raise ValueError('Invalid typed method link')
            if identity(link['target']) not in targets:
                raise ValueError('Dangling method link')
    if any(target not in targets for target in (aliases or {}).values()):
        raise ValueError('Dangling method alias')
    return dict(schema=SCHEMA, entries=entries, aliases=aliases or {}, postings=postings)


class Library:
    query = query

    def query_index(self, *args, **kwargs):
        with self.locked():
            index = self.index()
            return index, self.query(*args, **kwargs, index=index)

    def read_detail(self, ref, owner, index):
        with self.locked():
            return describe(self, self.record(ref, owner, index))

    def organization_view(self, index):
        root = self.root.parent if self.read_only else self.root
        marker = root / 'snapshot.json'
        if not marker.is_file():
            return None
        expected = read(marker).get('organization_sha256')
        if not expected:
            return None
        path = root / 'base/organization.json'
        if path.is_symlink() or digest(path) != expected:
            raise ValueError('Frozen method organization changed')
        view = read(path)
        if view['mode'] not in ('equivalent', 'shadow', 'ranked'):
            raise ValueError('Unknown method organization mode')
        return view

    def __init__(self, root, verifier=None):
        self.root = Path(root)
        self.overlay = (self.root / 'base/index.json').is_file()
        self.directory = self.root / 'changes' if self.overlay else self.root
        self.base = self.root / 'base' if self.overlay else None
        self.verifier = verifier
        self._mutex = threading.RLock()
        self._depth = 0
        self.read_only = self.root.name == 'base' and (self.root.parent / 'snapshot.json').is_file()

    @contextmanager
    def locked(self):
        with self._mutex:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            if not self.directory.exists():
                raise ValueError('Initialize the current-method library explicitly')
            mode = 'r' if self.read_only else 'a+'
            with (self.directory / 'write.lock').open(mode) as lock:
                fcntl.flock(lock, fcntl.LOCK_SH if self.read_only else fcntl.LOCK_EX)
                self._depth = 1
                try:
                    if (self.directory / '.pending.json').exists():
                        if self.read_only:
                            raise ValueError('Invalid unfinished read-only snapshot')
                        self._recover()
                    yield
                finally:
                    self._depth = 0
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def initialize(self):
        if (self.root / 'structured_v1').exists():
            raise ValueError('Legacy library requires explicit migration')
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.locked():
            for role in ROLES:
                for folder in ('records', 'programs'):
                    (self.directory / role / folder).mkdir(parents=True, exist_ok=True)
            if not (self.directory / 'index.json').exists():
                self._rebuild()
        return self.index()

    def _base_entries(self):
        if not self.overlay:
            return {}
        return read(self.base / 'index.json')['entries']

    def _raw_index(self):
        path = self.directory / 'index.json'
        if not path.exists() and not self.read_only:
            self._rebuild()
        index = read(path)
        if index.get('schema') != SCHEMA:
            raise ValueError('Current-method schema required')
        return index

    def index(self):
        with self.locked():
            delta = self._raw_index()
            if not self.overlay:
                return delta
            base = read(self.base / 'index.json')
            entries = {key: dict(row, path='base/' + row['path']) for key, row in base['entries'].items()}
            entries.update({key: dict(row, path='changes/' + row['path']) for key, row in delta['entries'].items()})
            return build_index(entries, dict(base['aliases'], **delta['aliases']))

    def revision(self):
        return object_hash(self.index())

    def tags(self, owner, stage):
        index = self.index()
        keys = set(index['postings']['owner'].get(owner, []))
        keys &= set(index['postings']['stage'].get(stage, []) + index['postings']['stage'].get('*', []))
        return sorted({tag for key in keys for tag in index['entries'][key]['tags']})

    def path(self, relative):
        relative = Path(relative)
        if relative.is_absolute() or '..' in relative.parts:
            raise PermissionError('Method objects must stay inside their library')
        if self.overlay and relative.parts[0] not in ('base', 'changes'):
            candidate = self.directory / relative
            candidate = candidate if candidate.is_file() else self.base / relative
        else:
            candidate = self.root / relative
        if not candidate.resolve().is_relative_to(self.root.resolve()) or any(
                parent.is_symlink() for parent in [candidate, *candidate.parents] if parent != self.root.parent):
            raise PermissionError('No linked external method objects')
        return candidate

    def record(self, ref, owner=None, index=None):
        with self.locked():
            index = self.index() if index is None else index
            if owner is not None and ref.get('owner') != owner:
                raise PermissionError('Read methods through their owning role')
            key = identity(ref)
            row = index['entries'].get(index['aliases'].get(key, key))
            if row is None:
                raise PermissionError('Method not present in this role snapshot')
            if any(ref.get(name) and ref[name] != row[name] for name in ('method_version', 'content_hash')):
                raise ValueError('Stale method checksum; reread the current method')
            record = read(self.path(row['path']))
            if object_hash(record) != row['content_hash']:
                raise ValueError('Method content checksum mismatch')
            return record

    def validate_ref(self, ref, owner=None):
        if not isinstance(ref, dict) or not {'owner', 'id'}.issubset(ref) or set(ref) - {
                'owner', 'id', 'method_version', 'content_hash'}:
            raise ValueError('Use owner/id and optional current checksums')
        return reference(self.record(ref, owner))

    def _metadata(self, record):
        return metadata(record, f"{record['owner']}/records/{record['id']}.json")

    def _validate_program(self, record):
        relative = record.get('program_relative')
        if not relative:
            return
        expected = f"{record['owner']}/programs/{record['program_hash']}.py"
        if relative != expected:
            raise ValueError('Program must use owner-scoped content addressing')
        path = self.path(relative)
        if object_hash(path.read_text()) != record['program_hash'] or digest(path) != record['code_sha256']:
            raise ValueError('Method program checksum mismatch')

    def _rebuild(self):
        entries, aliases = {}, {}
        for role in ROLES:
            for path in sorted((self.directory / role / 'records').glob('*.json')):
                record = read(path)
                if record != current_record(record) or record['owner'] != role or path.stem != record['id']:
                    raise ValueError('Invalid canonical method record')
                self._validate_program(record)
                entries[identity(record)] = self._metadata(record)
                for alias in record.get('aliases', []):
                    key = identity(dict(owner=role, id=alias))
                    if key in aliases and aliases[key] != identity(record):
                        raise ValueError('Conflicting method alias')
                    aliases[key] = identity(record)
        index = build_index(entries, aliases, self._base_entries())
        atomic_json(self.directory / 'index.json', index)
        return index

    def rebuild(self):
        if self.read_only:
            raise PermissionError('Initial snapshot is read-only')
        with self.locked():
            self._rebuild()
        return self.revision()

    def _gc(self, index):
        records = [read(self.directory / row['path']) for row in index['entries'].values()]
        referenced = {record['program_relative'] for record in records if record.get('program_relative')}
        for role in ROLES:
            for path in (self.directory / role / 'programs').glob('*.py'):
                if str(path.relative_to(self.directory)) not in referenced:
                    path.unlink()
        for path in self.directory.rglob('.writing-*'):
            path.unlink()

    def _recover(self):
        pending = read(self.directory / '.pending.json')
        if pending.get('schema') != SCHEMA:
            raise ValueError('Invalid pending method transaction')
        for relative, code in pending['programs'].items():
            path = self.directory / relative
            if Path(relative).is_absolute() or '..' in Path(relative).parts:
                raise ValueError('Invalid staged program path')
            atomic_bytes(path, code.encode())
        for record in pending['records']:
            record = current_record(record)
            atomic_json(self.directory / record['owner'] / 'records' / (record['id'] + '.json'), record)
        index = self._rebuild()
        self._gc(index)
        (self.directory / '.pending.json').unlink()

    def _write(self, records, programs=None):
        if self.read_only:
            raise PermissionError('Initial snapshot is read-only')
        programs = programs or {}
        index = self.index()
        changed = [current_record(record) for record in records if index['entries'].get(identity(record), {}).get(
            'content_hash') != object_hash(current_record(record))]
        if not changed:
            return 0
        entries = dict(index['entries'])
        for record in changed:
            entries[identity(record)] = self._metadata(record)
            relative = record.get('program_relative')
            if relative:
                expected = f"{record['owner']}/programs/{record['program_hash']}.py"
                code = programs.get(relative)
                if relative != expected:
                    raise ValueError('Invalid owner-scoped program')
                if code is None:
                    self._validate_program(record)
                elif object_hash(code) != record['program_hash'] or hashlib.sha256(code.encode()).hexdigest() != record['code_sha256']:
                    raise ValueError('Invalid staged program checksum')
        build_index(entries, index['aliases'])
        required = {record.get('program_relative') for record in changed}
        atomic_json(self.directory / '.pending.json', dict(schema=SCHEMA, records=changed,
            programs={path: code for path, code in programs.items() if path in required}))
        self._recover()
        return len(changed)

    def _prepare(self, owner, entry, code=None):
        if owner not in ROLES or entry.get('owner', owner) != owner:
            raise PermissionError('Cannot write another role memory')
        if set(entry) - EDIT_FIELDS:
            raise ValueError('Unsupported fields; certification is controller-owned')
        with self.locked():
            values = copy.deepcopy(entry)
            index = self.index()
            for link in values.get('links', []):
                if set(link) != {'relation', 'target'} or link['relation'] not in RELATIONS:
                    raise ValueError('Invalid typed method link')
                target = index['entries'].get(identity(link['target']))
                if target is None:
                    raise ValueError('Dangling method link')
                if any(link['target'].get(name) and link['target'][name] != target[name]
                        for name in ('method_version', 'content_hash')):
                    raise ValueError('Stale linked method checksum; reread the target')
            ref = values.pop('method_ref', None)
            if ref:
                old = self.record(ref, owner)
                record = current_record(normalize(dict(old, **values)))
            else:
                if any(not values.get(key) for key in ('description', 'conditions', 'exclusions', 'tags')):
                    raise ValueError('Experience needs description, conditions, exclusions and symptoms')
                method = dict(values, owner=owner)
                token = object_hash([method, code])
                record = current_record(normalize(dict(method, id='experience_' + token[:20],
                    method_version=token, maturity='provisional', executable=False, case_specific=True)))
                existing = self.index()['entries'].get(identity(record))
                old = self.record(existing['ref'], owner) if existing else None
            programs = {}
            if code is not None:
                token = object_hash(code)
                relative = f'{owner}/programs/{token}.py'
                record.update(program_relative=relative, program_hash=token,
                    code_sha256=hashlib.sha256(code.encode()).hexdigest())
                programs[relative] = code
            if old:
                record['validation_summary'] = merge_summary(old['validation_summary'], record['validation_summary'])
                if definition(record) != definition(old):
                    record = invalidate(record)
            return record, old, programs

    def prepare(self, owner, entry, code=None, index=None):
        record, old, programs = self._prepare(owner, entry, code)
        return stamp(record)

    def remember(self, owner, entry, evidence, code=None):
        with self.locked():
            record, old, programs = self._prepare(owner, entry, code)
            summary = empty_summary()
            outcome = 'checks_passed' if evidence.get('hard_pass') is True else (
                'checks_failed' if evidence.get('hard_pass') is False else 'unverified')
            summary['observed_outcomes'] = [outcome]
            if outcome == 'checks_failed':
                summary['failure_lessons'] = ['Independent checks have failed for this method; verify applicability on current inputs.']
            record['validation_summary'] = merge_summary(record['validation_summary'], summary)
            if evidence.get('geometry_reasoning'):
                record['geometry_reasoning_example'] = True
            record = stamp(record)
            if old and {key: value for key, value in record.items() if key != 'method_version'} == {
                    key: value for key, value in old.items() if key != 'method_version'}:
                record = old
            self._write([record], programs)
            return record

    def certify(self, owner, ref, receipts, completed=False, case_ids=None):
        record = self.record(ref, owner)
        if not receipts or any(not row.get('hard_pass') or row.get('review_status') != 'accepted' for row in receipts):
            raise ValueError('Independent checks and recorded review required')
        if record.get('geometry_reasoning_example'):
            raise ValueError('2D examples cannot certify recovered hidden shape')
        if self.verifier is None or not self.verifier(owner, reference(record), receipts, completed):
            raise ValueError('Certification requires current execution linkage')
        with self.locked():
            record = self.record(dict(reference(record), content_hash=object_hash(record)), owner)
            summary = empty_summary()
            summary.update(level='completed_run_validated' if completed else 'stage_validated',
                profiles=sorted({row['acceptance_profile'] for row in receipts if row.get('acceptance_profile')}))
            record['validation_summary'] = merge_summary(record['validation_summary'], summary)
            self._write([stamp(record)])

    def publish_from(self, source):
        if not isinstance(source, Library) or not source.overlay or self.overlay:
            raise ValueError('Publish only explicit current-format run changes into the shared library')
        with source.locked():
            verify_snapshot(source.root, read(source.root / 'snapshot.json'))
            base = read(source.base / 'index.json')
            incoming = [source.record(row['ref']) for row in source._raw_index()['entries'].values()]
            codes = {record['program_relative']: source.path(record['program_relative']).read_text()
                for record in incoming if record.get('program_relative')}
            with self.locked():
                current = self.index()
                updates, conflicts = [], []
                for record in incoming:
                    key = identity(record)
                    present = current['entries'].get(key)
                    initial = base['entries'].get(key)
                    if present and present['content_hash'] == object_hash(record):
                        continue
                    target = self.record(present['ref']) if present else None
                    initial_record = read(source.base / initial['path']) if initial else None
                    if target and (not initial or present['content_hash'] != initial['content_hash']):
                        if definition(target) == definition(record):
                            record = dict(target, validation_summary=merge_summary(target['validation_summary'], record['validation_summary']))
                        elif initial_record and definition(record) == definition(initial_record):
                            target = copy.deepcopy(target)
                            for field in ('failure_lessons', 'limitations', 'observed_outcomes', 'historical_labels'):
                                target['validation_summary'][field] = sorted(set(target['validation_summary'][field]) |
                                    set(record['validation_summary'][field]))
                            target['validation_summary']['historical_labels'] = sorted(set(target['validation_summary']['historical_labels']) |
                                {'Earlier definition profile: ' + profile for profile in record['validation_summary']['profiles']})
                            record = target
                        elif initial_record and definition(target) == definition(initial_record):
                            record = invalidate(dict(record, validation_summary=merge_summary(
                                target['validation_summary'], record['validation_summary'])))
                        else:
                            original = stable_ref(record)
                            record = invalidate(record)
                            record.update(id='candidate_' + object_hash([original, definition(record)])[:32],
                                conflict_of=original, needs_consolidation=True)
                            existing = current['entries'].get(identity(record))
                            if existing:
                                candidate = self.record(existing['ref'])
                                if definition(candidate) != definition(record):
                                    record['id'] = 'candidate_' + object_hash([record['id'], definition(candidate), definition(record)])[:32]
                                    existing = current['entries'].get(identity(record))
                                    candidate = self.record(existing['ref']) if existing else None
                                if candidate and definition(candidate) == definition(record):
                                    record['validation_summary'] = merge_summary(candidate['validation_summary'], record['validation_summary'])
                            conflicts.append(dict(method=original, candidate=stable_ref(record),
                                reason='Concurrent substantive changes; shared current method retained'))
                    updates.append(stamp(record))
                written = self._write(updates, codes)
                return dict(published=True, conflicts=conflicts, changed_methods=written,
                    changes_only=True, revision=self.revision(), source_content_retained=True)


class RoleMemory(MethodRoleMemory):
    def structured(self):
        return Library(self.directory.parent, self.verifier)

    def detail(self, ref, case_offset=0):
        if case_offset != 0:
            raise ValueError('Method-only memory has no case pagination')
        library = self.structured()
        ref = dict(owner=self.role, id=ref) if isinstance(ref, str) else ref
        with library.locked():
            return describe(library, library.record(ref, self.role))


def describe(library, record):
    result = copy.deepcopy(record)
    result.pop('program_relative', None)
    result.update(ref=reference(record), content_hash=object_hash(record), records_read=1,
        experience_records_read=1, old_case_workspace_required=False, reuse_requires_current_evidence=True)
    if record.get('program_relative'):
        library._validate_program(record)
        if record.get('case_specific') and not record.get('geometry_reasoning_example'):
            result['code_withheld'] = 'Re-derive parameters from current evidence; stored program is not replay authorization.'
        else:
            result['code'] = library.path(record['program_relative']).read_text()[:16000]
    return result


def snapshot_from(source, destination, run_name=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('New runtime snapshot only')
    with source.locked():
        index = source.index()
        base = Library(destination / 'base')
        base.initialize()
        shared_index = index if os.environ.get('JOINABLE_MEMORY_INDEX_REUSE', '1') == '1' else None
        records = [source.record(row['ref'], index=shared_index) for row in index['entries'].values()]
        codes = {record['program_relative']: source.path(record['program_relative']).read_text()
            for record in records if record.get('program_relative')}
        with base.locked():
            base._write(records, codes)
        Library(destination).initialize()
        snapshot = dict(schema=SCHEMA, initial_index_sha256=digest(destination / 'base/index.json'))
        settings_path = source.root / 'organization_policy.json'
        if settings_path.exists():
            settings = read(settings_path)
            if settings_path.is_symlink() or settings.get('mode') not in ('equivalent', 'shadow', 'ranked'):
                raise ValueError('Invalid organization policy')
            mode = 'ranked' if run_name and run_name in settings.get('ranked_runs', []) else settings['mode']
            view = dict(mode=mode, policy=settings, catalog=build_catalog(index, records))
            atomic_json(destination / 'base/organization.json', view)
            snapshot['organization_sha256'] = digest(destination / 'base/organization.json')
            snapshot['organization_mode'] = mode
        atomic_json(destination / 'snapshot.json', snapshot)
        for path in sorted((destination / 'base').rglob('*'), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        (destination / 'base').chmod(0o555)
    return snapshot


def frozen_snapshot(root):
    root = Path(root)
    if (root / 'snapshot.json').is_file():
        return read(root / 'snapshot.json')
    return dict(schema=SCHEMA, initial_index_sha256=digest(root / 'index.json'))


def verify_snapshot(root, snapshot):
    root = Path(root)
    base = root / 'base' if (root / 'base/index.json').is_file() else root
    if not snapshot or snapshot.get('schema') != SCHEMA or digest(base / 'index.json') != snapshot['initial_index_sha256']:
        raise ValueError('Frozen initial method index changed')
    library = Library(base)
    marker = read(root / 'snapshot.json') if (root / 'snapshot.json').exists() else {}
    if marker.get('organization_sha256') != snapshot.get('organization_sha256'):
        raise ValueError('Organization snapshot identity changed')
    if marker.get('organization_mode') != snapshot.get('organization_mode'):
        raise ValueError('Organization snapshot mode changed')
    if snapshot.get('organization_sha256'):
        library.organization_view({})
    with library.locked():
        if digest(base / 'index.json') != snapshot['initial_index_sha256']:
            raise ValueError('Frozen method index advanced during verification')
        index = library.index()
        shared_index = index if os.environ.get('JOINABLE_MEMORY_INDEX_REUSE', '1') == '1' else None
        for row in index['entries'].values():
            record = library.record(row['ref'], index=shared_index)
            library._validate_program(record)


def export_library(root, destination):
    destination = Path(destination)
    result = dict(schema=SCHEMA, roles={}, method_only=True, historical_cases_required=False)
    library = Library(root)
    with library.locked():
        index = library.index()
        for role in ROLES:
            methods = []
            for key in index['postings']['owner'].get(role, []):
                record = library.record(index['entries'][key]['ref'], role, index)
                method = describe(library, record)
                if record.get('program_relative'):
                    source = library.path(record['program_relative'])
                    target = destination / role / 'programs' / source.name
                    atomic_bytes(target, source.read_bytes())
                    method['archived_program'] = str(target.relative_to(destination / role))
                    method['archived_program_is_not_execution_authorization'] = True
                methods.append(method)
            atomic_json(destination / role / 'methods.json', dict(owner=role, methods=methods, cross_role_read_allowed=False))
            result['roles'][role] = len(methods)
    atomic_json(destination / 'manifest.json', result)
    return result
