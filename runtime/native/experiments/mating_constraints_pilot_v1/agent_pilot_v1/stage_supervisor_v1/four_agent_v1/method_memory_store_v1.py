import copy
from pathlib import Path

from common import ROLES, digest, object_hash, read, save
from knowledge.schema import RELATIONS, identity, metadata, reference
from knowledge.store import Library as HistoricalLibrary
from memory_store import RoleMemory


SCHEMA = 'four_role_method_memory_v1'
LEVELS = {'provisional': 0, 'stage_validated': 1, 'completed_run_validated': 2}
LEVEL_ALIASES = {'validated_on_completed_case': 'completed_run_validated'}
LIMITATION = 'Method-level historical validation only; current inputs require fresh checks. No universal fit, hidden shape, motion or GT certification.'
FIELDS = {'id', 'owner', 'method_version', 'stages', 'attachment_type', 'description',
    'reminder', 'conditions', 'exclusions', 'procedure', 'tags', 'issue_codes', 'classification',
    'record_kind', 'links', 'applicability_notice', 'operation', 'executable', 'case_specific',
    'reuse_requires_current_evidence', 'visibility', 'program_relative', 'program_hash',
    'code_sha256', 'maturity', 'validation_summary', 'validation_limitation',
    'strict_assembly_certified', 'geometry_reasoning_example'}
SUMMARY_FIELDS = {'level', 'observed_outcomes', 'profiles', 'failure_lessons', 'limitations',
    'historical_labels'}
FORBIDDEN = {'cases', 'case_ids', 'evidence_case_id', 'evidence', 'original_record',
    'validation_receipts', 'source_reference', 'evidence_reference', 'source', 'code_path',
    'run', 'attempt', 'input_version', 'failure_records', 'failures'}


def available(root):
    path = Path(root) / 'structured_v1/head.json'
    return path.is_file() and read(path).get('schema') == SCHEMA


def empty_summary():
    return dict(level='provisional', observed_outcomes=[], profiles=[], failure_lessons=[],
        limitations=[LIMITATION], historical_labels=[])


def merge_summary(left, right):
    result = empty_summary()
    for value in (left, right):
        if set(value) - SUMMARY_FIELDS or value.get('level', 'provisional') not in LEVELS:
            raise ValueError('Invalid method validation summary')
        if LEVELS[value.get('level', 'provisional')] > LEVELS[result['level']]:
            result['level'] = value['level']
        for field in SUMMARY_FIELDS - {'level'}:
            items = value.get(field, [])
            if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
                raise ValueError('Method summary values must be string lists')
            result[field] = sorted(set(result[field]) | set(items))
    return result


def assert_method_only(value):
    if isinstance(value, dict):
        if set(value) & FORBIDDEN:
            raise ValueError('Case/provenance objects do not belong in method memory')
        for key, child in value.items():
            if key == 'postings':
                if not isinstance(child, dict) or any(not isinstance(table, dict) or any(
                        not isinstance(keys, list) or any(not isinstance(item, str) for item in keys)
                        for keys in table.values()) for table in child.values()):
                    raise ValueError('Invalid inverted index')
            else:
                assert_method_only(child)
    elif isinstance(value, list):
        for child in value:
            assert_method_only(child)


def clean_record(record):
    result = {key: copy.deepcopy(value) for key, value in record.items() if key in FIELDS}
    result.setdefault('validation_summary', empty_summary())
    result['validation_summary'] = merge_summary(empty_summary(), result['validation_summary'])
    result['maturity'] = result['validation_summary']['level']
    result['validation_limitation'] = LIMITATION
    result['strict_assembly_certified'] = False
    result['reuse_requires_current_evidence'] = True
    result.setdefault('visibility', 'owner_only')
    assert_method_only(result)
    return result


class MethodLibrary(HistoricalLibrary):
    def __init__(self, root, verifier=None):
        super().__init__(root)
        self.verifier = verifier

    def index(self):
        if not available(self.root):
            raise ValueError('Explicit method-only library required; no automatic legacy upgrade')
        return super().index()

    def commit(self, entries, aliases=None):
        postings = {name: {} for name in ('owner', 'stage', 'issue', 'tag', 'token', 'attachment')}
        for key, entry in entries.items():
            assert_method_only(entry)
            attributes = dict(owner=[entry['owner']], stage=entry.get('stages') or ['*'],
                issue=entry['issue_codes'], tag=entry['tags'],
                token=sorted(set(entry['label_tokens'] + entry['prose_tokens'])),
                attachment=[entry.get('attachment_type') or '*'])
            for name, values in attributes.items():
                for value in values:
                    postings[name].setdefault(value, []).append(key)
            for link in entry.get('links', []):
                target = entries.get(identity(link['target']))
                if set(link) != {'relation', 'target'} or link['relation'] not in RELATIONS:
                    raise ValueError('Invalid method link')
                if target is None or target['ref'] != link['target']:
                    raise ValueError('Dangling or stale method link')
        aliases = aliases or {}
        if any(target not in entries for target in aliases.values()):
            raise ValueError('Dangling method alias')
        manifest = dict(schema=SCHEMA, records={key: row['path'] for key, row in entries.items()}, aliases=aliases)
        content = dict(schema=SCHEMA, entries=entries, aliases=aliases, postings=postings)
        manifest_path = self.put('manifests', manifest)
        index_path = self.put('indexes', content)
        save(self.directory / 'head.json', dict(schema=SCHEMA, revision=object_hash(content), index=index_path,
            manifest=manifest_path, manifest_hash=object_hash(manifest)))

    def meta(self, record):
        record = clean_record(record)
        result = metadata(record, self.put('records', record))
        result['validation_summary'] = record['validation_summary']
        assert_method_only(result)
        return result

    def initialize(self):
        with self.locked():
            if (self.directory / 'head.json').exists():
                return self.index()
            self.commit({})
        return self.index()

    def rebuild(self):
        with self.locked():
            head = read(self.directory / 'head.json')
            manifest = read(self.path(head['manifest']))
            if object_hash(manifest) != head['manifest_hash']:
                raise ValueError('Method manifest checksum mismatch')
            entries = {}
            for key, relative in manifest['records'].items():
                record = read(self.path(relative))
                if Path(relative).stem != object_hash(record) or identity(record) != key:
                    raise ValueError('Method record checksum mismatch')
                entries[key] = self.meta(record)
            self.commit(entries, manifest['aliases'])
        return self.revision()

    def prepare(self, owner, entry, code=None, index=None):
        return clean_record(super().prepare(owner, entry, code, index))

    def remember(self, owner, entry, evidence, code=None):
        with self.locked():
            index = copy.deepcopy(self.index())
            record = self.prepare(owner, entry, code, index)
            if code is not None:
                relative = 'programs/' + object_hash(code) + '.py'
                path = self.path(relative)
                if path.exists() and path.read_text() != code:
                    raise ValueError('Method program hash conflict')
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(code)
                record.update(program_relative=relative, program_hash=object_hash(code), code_sha256=digest(path))
            outcome = ('checks_passed' if evidence.get('hard_pass') is True else
                'checks_failed' if evidence.get('hard_pass') is False else 'unverified')
            summary = empty_summary()
            summary['observed_outcomes'] = [outcome]
            if outcome == 'checks_failed':
                summary['failure_lessons'] = ['Independent checks have failed for this method; verify applicability on current inputs.']
            record['validation_summary'] = merge_summary(record['validation_summary'], summary)
            if evidence.get('geometry_reasoning'):
                record['geometry_reasoning_example'] = True
            record = clean_record(record)
            index['entries'][identity(record)] = self.meta(record)
            self.commit(index['entries'], index['aliases'])
            return record

    def certify(self, owner, ref, receipts, completed=False, case_ids=None):
        if not receipts or any(not row.get('hard_pass') or row.get('review_status') != 'accepted' for row in receipts):
            raise ValueError('Independent checks and recorded review required')
        record = self.record(ref, owner)
        if record.get('geometry_reasoning_example'):
            raise ValueError('2D geometry examples cannot certify recovered hidden shape')
        if self.verifier is None or not self.verifier(owner, reference(record), receipts, completed):
            raise ValueError('Certification requires current execution linkage, not historical cases')
        with self.locked():
            index = copy.deepcopy(self.index())
            record = self.record(ref, owner, index)
            summary = empty_summary()
            summary['level'] = 'completed_run_validated' if completed else 'stage_validated'
            summary['profiles'] = sorted({row['acceptance_profile'] for row in receipts if row.get('acceptance_profile')})
            record['validation_summary'] = merge_summary(record['validation_summary'], summary)
            record = clean_record(record)
            index['entries'][identity(record)] = self.meta(record)
            self.commit(index['entries'], index['aliases'])

    @staticmethod
    def definition(record):
        mutable = {'validation_summary', 'maturity', 'validation_limitation', 'strict_assembly_certified'}
        return {key: value for key, value in record.items() if key not in mutable}

    def publish_from(self, source):
        incoming = source.index()
        with self.locked():
            target = copy.deepcopy(self.index())
            merged_records = {}
            for key, meta in incoming['entries'].items():
                new = source.record(meta['ref'], index=incoming)
                old_meta = target['entries'].get(key)
                old = self.record(old_meta['ref'], index=target) if old_meta else None
                if old and self.definition(old) != self.definition(new):
                    return dict(published=False, conflicts=[dict(ref=meta['ref'], reason='Method definition conflict')],
                        revision=self.revision(), no_maturity_downgrade=True)
                merged = copy.deepcopy(old or new)
                merged['validation_summary'] = merge_summary(merged['validation_summary'], new['validation_summary'])
                merged_records[key] = clean_record(merged)
            aliases = dict(target['aliases'])
            for key, value in incoming['aliases'].items():
                if key in aliases and aliases[key] != value:
                    return dict(published=False, conflicts=[dict(alias=key, reason='Method alias conflict')], revision=self.revision())
                aliases[key] = value
            for key, record in merged_records.items():
                if record.get('program_relative'):
                    source_path = source.path(record['program_relative'])
                    code = source_path.read_text()
                    if object_hash(code) != record['program_hash'] or digest(source_path) != record['code_sha256']:
                        raise ValueError('Method program checksum mismatch')
                    destination = self.path(record['program_relative'])
                    if destination.exists() and destination.read_text() != code:
                        raise ValueError('Published method program changed')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not destination.exists():
                        destination.write_text(code)
                target['entries'][key] = self.meta(record)
            self.commit(target['entries'], aliases)
        return dict(published=True, conflicts=[], revision=self.revision(), no_maturity_downgrade=True,
            method_only=True, historical_cases_required=False)


class MethodRoleMemory(RoleMemory):
    def __init__(self, directory, role, verifier=None, observer=None):
        super().__init__(directory, role)
        self.verifier = verifier
        self.observer = observer

    def structured(self):
        return MethodLibrary(self.directory.parent, self.verifier)

    def detail(self, identity, case_offset=0):
        if case_offset != 0:
            raise ValueError('Method-only memory has no case pagination')
        record = self.lookup(identity)
        result = copy.deepcopy(record)
        result.pop('program_relative', None)
        result.update(ref=reference(record), content_hash=object_hash(record), records_read=1,
            experience_records_read=1, old_case_workspace_required=False, reuse_requires_current_evidence=True)
        if record.get('program_relative'):
            code = self.structured().path(record['program_relative']).read_text()
            if object_hash(code) != record['program_hash']:
                raise ValueError('Method program checksum mismatch')
            if record.get('case_specific') and not record.get('geometry_reasoning_example'):
                result['code_withheld'] = 'Re-derive parameters from current evidence; stored program is not replay authorization.'
            else:
                result['code'] = code[:16000]
        return result

    def remember(self, entry, evidence, code=None):
        record = self.structured().remember(self.role, entry, evidence, code)
        if self.observer:
            self.observer(self.role, reference(record), evidence)
        return dict(record, evidence_case_id=None)

    def entries(self):
        library = self.structured()
        return [library.record(meta['ref'], self.role) for meta in library.index()['entries'].values() if meta['owner'] == self.role]


def export_library(root, destination):
    destination = Path(destination)
    result = dict(schema=SCHEMA, roles={}, method_only=True, historical_cases_required=False)
    for role in ROLES:
        memory = MethodRoleMemory(root, role)
        methods = []
        for record in memory.entries():
            method = memory.detail(reference(record))
            if record.get('program_relative'):
                source = memory.structured().path(record['program_relative'])
                target = destination / role / 'programs' / source.name
                if object_hash(source.read_text()) != record['program_hash']:
                    raise ValueError('Method program checksum mismatch')
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and digest(target) != digest(source):
                    raise ValueError('Portable method program changed')
                if not target.exists():
                    target.write_bytes(source.read_bytes())
                method['archived_program'] = str(target.relative_to(destination / role))
                method['archived_program_is_not_execution_authorization'] = True
            methods.append(method)
        save(destination / role / 'methods.json', dict(owner=role, methods=methods, cross_role_read_allowed=False))
        result['roles'][role] = len(methods)
    save(destination / 'manifest.json', result)
    return result
