import copy
from contextlib import contextmanager
import fcntl
from pathlib import Path

from common import OWNERS, ROLES, digest, object_hash, read, save
from knowledge.lookup import tokens
from knowledge.schema import LINKS, RELATIONS, applicable, canonical, identity, metadata, normalize, reference, score


INDEX_CACHE = {}
MATURITY = {'provisional': 0, 'stage_validated': 1, 'validated_on_completed_case': 2}


def available(root):
    return (Path(root) / 'structured_v1/head.json').is_file()


def frozen_snapshot(root):
    if not available(root):
        return None
    library = Library(root)
    head = read(library.directory / 'head.json')
    return dict(head, index_sha256=digest(library.path(head['index'])))


def verify_snapshot(root, snapshot):
    if snapshot:
        library = Library(root)
        if digest(library.path(snapshot['index'])) != snapshot['index_sha256']:
            raise ValueError('Frozen initial experience index changed')
        if object_hash(read(library.path(snapshot['index']))) != snapshot['revision']:
            raise ValueError('Frozen initial experience revision changed')
        if snapshot.get('manifest') and object_hash(read(library.path(snapshot['manifest']))) != snapshot['manifest_hash']:
            raise ValueError('Frozen initial experience manifest changed')


def legacy_records(root):
    root = Path(root)
    for role in ROLES:
        catalog = root / role / 'catalog.json'
        if catalog.exists():
            for row in read(catalog)['methods']:
                yield dict(row), catalog
        for path in sorted((root / role / 'learned').glob('*/record.json')):
            yield read(path), path


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = self.root / 'structured_v1'

    def path(self, relative):
        path = (self.directory / relative).resolve()
        if not path.is_relative_to(self.directory.resolve()):
            raise ValueError('Memory path escaped its library')
        return path

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / 'write.lock').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def index(self):
        head = read(self.directory / 'head.json')
        key = (str(self.directory.resolve()), head['revision'])
        if key not in INDEX_CACHE:
            content = read(self.path(head['index']))
            if object_hash(content) != head['revision']:
                raise ValueError('Memory index checksum mismatch')
            if len(INDEX_CACHE) >= 64:
                INDEX_CACHE.clear()
            INDEX_CACHE[key] = content
        return INDEX_CACHE[key]

    def revision(self):
        return read(self.directory / 'head.json')['revision']

    def put(self, folder, value):
        relative = folder + '/' + object_hash(value) + '.json'
        path = self.path(relative)
        if path.exists():
            if read(path) != value:
                raise ValueError('Content-addressed memory object changed')
        else:
            save(path, value)
        return relative

    def record(self, ref, owner=None, index=None):
        index = self.index() if index is None else index
        key = identity(ref)
        if owner is not None and ref['owner'] != owner:
            raise PermissionError('Read experience through its owning role')
        key = index.get('aliases', {}).get(key, key)
        row = index['entries'].get(key)
        if row is None:
            raise PermissionError('Experience is not present in this role snapshot')
        if ref.get('method_version') and ref['method_version'] != row['method_version']:
            raise ValueError('Stale experience version; resolve against current library')
        result = read(self.path(row['path']))
        if object_hash(result) != row['content_hash']:
            raise ValueError('Experience content checksum mismatch')
        return result

    def validate_ref(self, ref, owner=None):
        if not isinstance(ref, dict) or set(ref) != {'owner', 'id', 'method_version'}:
            raise ValueError('Use owner, id and method_version for an experience reference')
        return reference(self.record(ref, owner))

    def commit(self, entries, cases, aliases=None):
        postings = {name: {} for name in ('owner', 'stage', 'issue', 'tag', 'token', 'attachment')}
        for key, entry in entries.items():
            attributes = dict(owner=[entry['owner']], stage=entry.get('stages') or ['*'],
                issue=entry['issue_codes'], tag=entry['tags'],
                token=sorted(set(entry['label_tokens'] + entry['prose_tokens'])),
                attachment=[entry.get('attachment_type') or '*'])
            for name, values in attributes.items():
                for value in values:
                    postings[name].setdefault(value, []).append(key)
            for link in entry.get('links', []):
                if set(link) != {'relation', 'target'} or link['relation'] not in RELATIONS:
                    raise ValueError('Invalid typed experience link')
                target = entries.get(identity(link['target']))
                if target is None or target['ref'] != link['target']:
                    raise ValueError('Dangling or stale experience link')
        content = dict(schema='four_role_memory_v1', entries=entries, cases=cases,
            aliases=aliases or {}, postings=postings)
        manifest = dict(records={key: entry['path'] for key, entry in entries.items()}, cases=cases, aliases=aliases or {})
        manifest_path = self.put('manifests', manifest)
        relative = self.put('indexes', content)
        save(self.directory / 'head.json', dict(schema='four_role_memory_v1', revision=object_hash(content), index=relative,
            manifest=manifest_path, manifest_hash=object_hash(manifest)))

    def rebuild(self):
        with self.locked():
            head = read(self.directory / 'head.json')
            manifest = read(self.path(head['manifest']))
            if object_hash(manifest) != head['manifest_hash']:
                raise ValueError('Canonical record manifest changed')
            entries = {}
            for key, relative in manifest['records'].items():
                record = read(self.path(relative))
                if Path(relative).stem != object_hash(record) or key != identity(record):
                    raise ValueError('Canonical record checksum mismatch')
                entries[key] = metadata(record, relative)
            self.commit(entries, manifest['cases'], manifest['aliases'])
        return self.revision()

    def meta(self, record):
        return metadata(record, self.put('records', record))

    def tags(self, owner, stage):
        index = self.index()
        keys = set(index['postings']['owner'].get(owner, []))
        keys &= set(index['postings']['stage'].get(stage, []) + index['postings']['stage'].get('*', []))
        return sorted({tag for key in keys for tag in index['entries'][key]['tags']})

    def case(self, entry, evidence, original=None):
        case_id = object_hash([reference(entry), evidence])
        result = dict(id=case_id, method_ref=reference(entry), evidence=copy.deepcopy(evidence),
            input_version=evidence.get('scope', evidence.get('input_version')),
            outcome='failed' if evidence.get('hard_pass') is False else 'unverified',
            validation_level='provisional', validation_receipts=[], failures=[],
            original_record=original, visibility='owner_only')
        if evidence.get('hard_pass') is False:
            result['failures'] = [copy.deepcopy(evidence)]
        return result

    def query(self, owner, stage, symptoms, attachment_type, evidence_hash, offset=0, excluded=None, routing=False, conceptual=False):
        if type(offset) is not int or offset < 0 or offset % 5:
            raise ValueError('Offset must be a nonnegative multiple of five')
        if not routing and owner != 'global' and OWNERS.get(stage) != owner:
            raise PermissionError('Cannot query another role stage')
        symptoms = canonical(symptoms)
        excluded = excluded or []
        revision = self.revision()
        cache_key = object_hash([revision, owner, stage, symptoms, attachment_type, evidence_hash, offset, excluded, routing, conceptual])
        cache = self.directory / 'cache' / owner / (cache_key + '.json')
        if cache.exists():
            return dict(read(cache), cached=True, records_read=0, index_candidates_scored=0)
        index = self.index()
        candidates = set()
        from knowledge.schema import ALIASES
        if symptoms:
            for tag in symptoms:
                candidates.update(index['postings']['tag'].get(tag, []))
                candidates.update(index['postings']['issue'].get(ALIASES.get(tag, tag), []))
            for word in tokens(' '.join(symptoms)):
                candidates.update(index['postings']['token'].get(word, []))
        else:
            candidates.update(index['entries'])
        if not routing:
            candidates &= set(index['postings']['owner'].get(owner, []))
            candidates &= set(index['postings']['stage'].get(stage, []) + index['postings']['stage'].get('*', []))
        excluded_keys = {object_hash(ref) for ref in excluded}
        ranked = []
        for key in candidates:
            entry = index['entries'][key]
            matches = applicable(entry, None if routing else stage, attachment_type)
            if conceptual:
                matches = not entry.get('stages') or stage in entry['stages']
            if not matches or object_hash(entry['ref']) in excluded_keys:
                continue
            strength, explanation = score(symptoms, entry)
            if strength:
                ranked.append((strength, key, explanation))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        selected = []
        directions = set()
        for strength, key, explanation in ranked[offset:]:
            entry = index['entries'][key]
            if routing:
                target_stage = next(iter(entry['owner_stages']), None)
                direction = (entry['owner'], target_stage)
                if direction not in directions and len(directions) >= 3:
                    continue
                directions.add(direction)
                row = dict(ref=entry['ref'], owner=entry['owner'], target_stage=target_stage,
                    issue_codes=entry['issue_codes'], record_kind=entry['record_kind'],
                    observed_stage=stage, match_explanation=explanation,
                    cause_confirmed=False, current_evidence_required=True)
            else:
                fields = ('id', 'owner', 'stages', 'summary', 'conditions', 'exclusions', 'maturity',
                    'executable', 'case_specific', 'method_version', 'record_kind', 'issue_codes', 'applicability_notice')
                row = {name: entry[name] for name in fields if name in entry}
                for name in ('summary', 'conditions', 'exclusions', 'applicability_notice'):
                    if name in row and isinstance(row[name], str):
                        row[name] = row[name][:160 if name == 'summary' else 120]
                row['linked_methods'] = len(entry.get('links', []))
                row['details_required'] = True
                row['match_explanation'] = explanation[:160]
            if conceptual:
                row.update(executable=False, applicability_confirmed=False,
                    transfer_warning='Conceptual reference from another or unconfirmed attachment context; rederive current geometry and use a new verified proposal, not old coordinates or automatic replay.')
            selected.append(row)
            if len(selected) == 5:
                break
        result = dict(methods=selected, total_relevant=len(ranked),
            next_offset=offset + 5 if not routing and offset + 5 < len(ranked) else None,
            evidence_hash=evidence_hash, library_revision=revision, cached=False,
            records_read=0, index_candidates_scored=len(candidates),
            lookup_limitation='Index matches are hypotheses, not causal findings, authorization or proof no other method exists.')
        save(cache, result)
        return result

    def prepare(self, owner, entry, code=None, index=None):
        if entry.get('owner', owner) != owner:
            raise PermissionError('Cannot write another role memory')
        allowed = {'owner', 'stages', 'description', 'conditions', 'exclusions', 'tags', 'procedure',
            'attachment_type', 'issue_codes', 'record_kind', 'links', 'method_ref'}
        if set(entry) - allowed:
            raise ValueError('Unsupported experience fields; provenance and certification are controller-owned')
        if not entry.get('method_ref') and any(not entry.get(key) for key in ('description', 'conditions', 'exclusions', 'tags')):
            raise ValueError('Experience needs description, conditions, exclusions and symptoms')
        entry = dict(entry)
        source_ref = entry.pop('method_ref', None)
        index = self.index() if index is None else index
        if source_ref:
            self.validate_ref(source_ref, owner)
            record = self.record(source_ref, owner, index)
            fields = ('description', 'conditions', 'exclusions', 'procedure', 'stages', 'attachment_type', 'tags', 'issue_codes', 'record_kind', 'links')
            if any(key in entry and entry[key] != record.get(key) for key in fields) or (
                code is not None and object_hash(code) != record.get('program_hash')):
                raise ValueError('Changed method or applicability must be saved as a new candidate')
        else:
            method = dict(entry, owner=owner)
            method_hash = object_hash([method, code])
            record = normalize(dict(method, id='experience_' + method_hash[:20], method_version=method_hash,
                maturity='provisional', executable=False, case_specific=True))
            if identity(record) in index['entries']:
                record = self.record(reference(record), owner, index)
        for link in record['links']:
            if set(link) != {'relation', 'target'} or link['relation'] not in RELATIONS:
                raise ValueError('Invalid typed experience link')
            self.validate_ref(link['target'])
        return record

    def remember(self, owner, entry, evidence, code=None):
        with self.locked():
            index = copy.deepcopy(self.index())
            record = self.prepare(owner, entry, code, index)
            if code is not None:
                relative = 'programs/' + object_hash(code) + '.py'
                path = self.path(relative)
                if path.exists() and path.read_text() != code:
                    raise ValueError('Program hash conflict')
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(code)
                record.update(program_relative=relative, program_hash=object_hash(code), code_sha256=digest(path))
            case = self.case(record, evidence)
            if case['id'] not in index['cases']:
                index['cases'][case['id']] = self.put('cases', case)
                record['case_ids'] = list(dict.fromkeys(record['case_ids'] + [case['id']]))
            record.setdefault('evidence', evidence)
            failure = dict(case_id=case['id'], hard_pass=False)
            if evidence.get('hard_pass') is False and failure not in record['failures']:
                record['failures'].append(failure)
            index['entries'][identity(record)] = self.meta(record)
            self.commit(index['entries'], index['cases'], index['aliases'])
            return dict(record, evidence_case_id=case['id'])

    def certify(self, owner, ref, receipts, completed=False, case_ids=None):
        if not receipts or any(not row.get('hard_pass') or row.get('review_status') != 'accepted' for row in receipts):
            raise ValueError('Independent checks and recorded review required')
        with self.locked():
            index = copy.deepcopy(self.index())
            record = self.record(ref, owner, index)
            selected = case_ids or (record['case_ids'] if len(record['case_ids']) == 1 else [])
            if not selected or not set(selected).issubset(record['case_ids']):
                raise ValueError('Certification must identify the exact case evidence')
            level = 'validated_on_completed_case' if completed else 'stage_validated'
            hashes = [row['artifact_hash'] for row in receipts]
            for case_id in selected:
                case = read(self.path(index['cases'][case_id]))
                if case['evidence'].get('hard_pass') is False:
                    raise ValueError('A failed case cannot inherit another attempt acceptance')
                case['outcome'] = 'accepted_in_recorded_scope'
                if MATURITY[level] > MATURITY.get(case['validation_level'], 0):
                    case['validation_level'] = level
                case['validation_receipts'] = sorted(set(case['validation_receipts'] + hashes))
                index['cases'][case_id] = self.put('cases', case)
            if record.get('maturity') in MATURITY and MATURITY[level] > MATURITY[record['maturity']]:
                record['maturity'] = level
            record['validation_receipts'] = sorted(set(record.get('validation_receipts', []) + hashes))
            profiles = {row['acceptance_profile'] for row in receipts if row.get('acceptance_profile')}
            record['validation_profiles'] = sorted(set(record.get('validation_profiles', [])) | profiles)
            record['strict_assembly_certified'] = False
            record['validation_limitation'] = 'Validation applies only to the cited cases and profiles; not general repair or GT recovery.'
            index['entries'][identity(record)] = self.meta(record)
            self.commit(index['entries'], index['cases'], index['aliases'])

    def publish_from(self, source):
        incoming = source.index()
        conflicts = []
        with self.locked():
            target = copy.deepcopy(self.index())
            for key, meta in incoming['entries'].items():
                new = source.record(meta['ref'], index=incoming)
                old_meta = target['entries'].get(key)
                old = self.record(old_meta['ref'], index=target) if old_meta else None
                if old and (old['method_version'] != new['method_version'] or self.definition(old) != self.definition(new)):
                    conflicts.append(dict(ref=meta['ref'], reason='Method definition conflict; published version retained'))
                    return dict(conflicts=conflicts, revision=self.revision(), published=False,
                        no_maturity_downgrade=True, source_evidence_retained=True)
                merged = copy.deepcopy(old or new)
                merged['case_ids'] = list(dict.fromkeys(merged['case_ids'] + new['case_ids']))
                merged['failures'] = list({object_hash(row): row for row in merged.get('failures', []) + new.get('failures', [])}.values())
                merged['validation_receipts'] = sorted(set(merged.get('validation_receipts', []) + new.get('validation_receipts', [])))
                merged['validation_profiles'] = sorted(set(merged.get('validation_profiles', []) + new.get('validation_profiles', [])))
                if MATURITY.get(new.get('maturity'), -1) > MATURITY.get(merged.get('maturity'), -1):
                    merged['maturity'] = new['maturity']
                for field in ('strict_assembly_certified', 'validation_limitation'):
                    if field in new:
                        merged[field] = new[field]
                for case_id in new['case_ids']:
                    case = read(source.path(incoming['cases'][case_id]))
                    if case_id in target['cases']:
                        current = read(self.path(target['cases'][case_id]))
                        if current['evidence'] != case['evidence'] or current['method_ref'] != case['method_ref']:
                            raise ValueError('Conflicting evidence identity')
                        if MATURITY.get(current['validation_level'], 0) > MATURITY.get(case['validation_level'], 0):
                            case['validation_level'] = current['validation_level']
                            case['outcome'] = current['outcome']
                        case['validation_receipts'] = sorted(set(current['validation_receipts'] + case['validation_receipts']))
                    if case.get('original_record'):
                        self.copy_object(source, case['original_record'])
                    target['cases'][case_id] = self.put('cases', case)
                if merged.get('program_relative'):
                    relative = merged['program_relative']
                    if not self.path(relative).exists():
                        path = self.path(relative)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(source.path(relative).read_bytes())
                target['entries'][key] = self.meta(merged)
            for key, value in incoming['aliases'].items():
                if key in target['aliases'] and target['aliases'][key] != value:
                    conflicts.append(dict(alias=key, reason='Alias conflict retained'))
                    return dict(conflicts=conflicts, revision=self.revision(), published=False,
                        no_maturity_downgrade=True, source_evidence_retained=True)
                elif value in target['entries']:
                    target['aliases'][key] = value
            self.commit(target['entries'], target['cases'], target['aliases'])
        return dict(conflicts=conflicts, revision=self.revision(), published=True, no_maturity_downgrade=True)

    @staticmethod
    def definition(record):
        mutable = {'case_ids', 'evidence', 'failures', 'maturity', 'validation_receipts', 'validation_profiles',
            'validation_limitation', 'strict_assembly_certified'}
        return {key: value for key, value in record.items() if key not in mutable}

    def copy_object(self, source, relative):
        content = read(source.path(relative))
        if self.put(relative.split('/')[0], content) != relative:
            raise ValueError('Archived source hash mismatch')


def initialize(root):
    library = Library(root)
    with library.locked():
        if available(root):
            return read(library.directory / 'migration.json')
        originals = list(legacy_records(root))
        entries, cases, records, mapping, sources = {}, {}, {}, [], {}
        for original, path in originals:
            sources[str(path.relative_to(root))] = digest(path)
            record = normalize(original)
            if record['id'] == 'rectangular_relation_and_fit':
                record['attachment_type'] = 'rectangular_through_channel'
            key = identity(record)
            if key in records:
                raise ValueError('Duplicate legacy memory identity')
            archived = library.put('originals', original)
            if record.get('code_path') and Path(record['code_path']).is_file():
                code = Path(record['code_path']).read_text()
                relative = 'programs/' + object_hash(code) + '.py'
                destination = library.path(relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(code)
                record.update(program_relative=relative, program_hash=object_hash(code))
                sources['code:' + record['code_path']] = digest(record['code_path'])
            evidence = original.get('evidence') or dict(source=str(path), source_sha256=digest(path), historical_only=True)
            case = library.case(record, evidence, archived)
            case['historical_maturity'] = original.get('maturity')
            case['validation_receipts'] = original.get('validation_receipts', [])
            record['case_ids'] = [case['id']]
            cases[case['id']] = library.put('cases', case)
            records[key] = record
            mapping.append(dict(legacy_id=original['id'], owner=record['owner'], method_ref=reference(record),
                case_id=case['id'], source=str(path.relative_to(root)), original_record=archived,
                classification=record['classification'], issue_codes=record['issue_codes']))
        for key, record in records.items():
            for relation, owner, target_id in LINKS.get(record['id'], []):
                target = records.get(owner + ':' + target_id)
                if target:
                    record['links'].append(dict(relation=relation, target=reference(target)))
            for old_ref in record.get('cross_references', []):
                targets = [target for target in records.values() if target['id'] == old_ref]
                if len(targets) == 1:
                    record['links'].append(dict(relation='related', target=reference(targets[0])))
            record['links'] = list({object_hash(link): link for link in record['links']}.values())
            entries[key] = library.meta(record)
        report = dict(schema='four_role_memory_v1', workflow='v1', source_count=len(originals),
            source_hashes=sources, mappings=mapping, no_sources_modified=True,
            cases_not_semantically_merged=True, GT_read=False)
        save(library.directory / 'migration.json', report)
        library.commit(entries, cases)
        return report
