from pathlib import Path

from common import HERE, OWNERS, ROLES, SUP, digest, object_hash, read, save
from knowledge.lookup import relevance

GLOBAL_LESSONS = {'global_distortion_requires_upstream_rework', 'feasible_is_not_true_recovery',
    'evidence_before_regeneration', 'bounded_raw_mesh_repair_v2'}
MIGRATION_TYPES = {'rectangular_relation_and_fit': 'rectangular_through_channel'}


def classify(entry):
    stages = entry.get('stages', [])
    if entry['id'] in GLOBAL_LESSONS or not stages:
        return 'global'
    if entry.get('operation') in ('shell', 'collinear'):
        return 'trellis'
    if entry.get('operation') == 'exact_rays':
        return 'assembly'
    roles = {OWNERS[stage] for stage in stages if stage in OWNERS}
    if len(roles) != 1:
        return 'global'
    return next(iter(roles))


def migrate(destination):
    destination = Path(destination)
    if (destination / 'migration.json').exists():
        from knowledge.store import initialize
        initialize(destination)
        return read(destination / 'migration.json')
    sources = [SUP / 'memory/catalog.json',
        SUP / 'ball_socket_mm_v1/region_material_policy_continuation_v3/memory/catalog.json',
        SUP / 'slot_slider_independence_v1/memory/catalog.json']
    sources += list((SUP / 'ball_socket_mm_v1/region_material_policy_continuation_v3/memory/learned').glob('*/record.json'))
    sources += list((SUP / 'drawer_housing_v1').glob('**/memory/learned/*/record.json'))
    hashes, records = {}, {}
    for source in sources:
        if not source.is_file():
            continue
        hashes[str(source)] = digest(source)
        content = read(source)
        for entry in content.get('methods', [content]):
            if not isinstance(entry, dict) or 'id' not in entry:
                continue
            key = entry['id']
            if key in records:
                if entry.get('maturity') != 'validated_on_completed_case':
                    continue
            role = classify(entry)
            code = Path(entry['code_path']) if entry.get('code_path') else None
            case_specific = key.startswith('learned_') or entry.get('operation') == 'learned_script'
            records[key] = dict(entry, owner=role, source=str(source), source_sha256=hashes[str(source)],
                attachment_type=MIGRATION_TYPES.get(key, entry.get('attachment_type')),
                historical_maturity=entry.get('maturity'), case_specific=case_specific,
                method_version=entry.get('method_version', digest(code) if code and code.is_file() else object_hash(entry)),
                executable=bool(entry.get('operation') in ('shell', 'collinear', 'exact_rays') and not case_specific),
                source_code_sha256=digest(code) if code and code.is_file() else None,
                reuse_requires_current_evidence=True)
    local = [
        dict(id='mm_visible_symmetry_guidance', owner='mm', stages=['mm'], tags=['symmetry', 'missing_target'],
            conditions='Only currently visible A symmetry or straight edges support guidance.',
            exclusions='No GT or B dimensions. Preserve pixels outside the occluder mask.',
            reminder='Prefer visible geometric guidance to repeated wording changes with no new evidence.'),
        dict(id='trellis_cleanup_before_rejecting_topology', owner='trellis', stages=['trellis', 'cleanup', 'solid'],
            tags=['open_boundary', 'multiple_components', 'inconsistent_winding'],
            conditions='Body and target appearance supported; finite mesh.',
            exclusions='Not a remedy for globally wrong body or missing target.',
            reminder='Raw topology defects require diagnosis and cleanup, not immediate regeneration. Never blindly retain the largest component.'),
        dict(id='assembly_region_revision_not_terminal', owner='assembly', stages=['repair', 'assembly'],
            tags=['outside_region', 'thin_backing', 'missing_bore', 'radial_fit'],
            conditions='A-supported interface and approved scale.', exclusions='No global scaling or arbitrary interface invention.',
            reminder='Propose a 3D region covering removal AND addition. Ask global for a reasoned revision when insufficient; no fixed image-mask or 5% gate.'),
        dict(id='assembly_block_in_fixed_recess_workflow', owner='assembly', stages=['candidates', 'repair', 'assembly'],
            attachment_type='rectangular_block_in_fixed_recess', tags=['rectangle', 'containment', 'clearance', 'identity_repair'],
            conditions='Current A is a supported solid block; complete B recess is independently detected after A candidates freeze.',
            exclusions='Not a spherical socket, no hidden A cavity to reconstruct; not a source of GT pose or case dimensions.',
            cross_references=['rectangular_relation_and_fit'],
            reminder='Use the registered A block/B recess adapter. First try identity repair and actual default search. Address measured fit failures locally rather than speculative cap surgery. The exploratory profile is not strict CAD certification.'),
        dict(id='global_route_causes_not_symptoms', owner='global', stages=[],
            tags=['global_distortion', 'repeated_action', 'handoff', 'upstream_failure'],
            conditions='Use current versioned stage evidence.', exclusions='No main-session rescue or numerical override.',
            reminder='Return actual generating defects upstream. Local assembly edits must not hide global shape errors. Stop unchanged repetition, not useful work at a token total.')]
    for entry in local:
        records[entry['id']] = dict(entry, maturity='controller_policy', executable=False, case_specific=False, method_version=object_hash(entry))
    for role in ROLES:
        save(destination / role / 'catalog.json', dict(methods=[entry for entry in records.values() if entry['owner'] == role]))
    save(destination / 'global/cross_role_index.json', [dict(id=entry['id'], owner=entry['owner'],
        tags=entry.get('tags', [])) for entry in records.values() if entry['owner'] != 'global'])
    record = dict(sources=hashes, methods=len(records), source_libraries_read_only=True)
    save(destination / 'migration.json', record)
    from knowledge.store import initialize
    initialize(destination)
    return record


class RoleMemory:
    def __init__(self, directory, role):
        if role not in ROLES:
            raise ValueError('Unknown memory role')
        self.role = role
        self.directory = Path(directory) / role

    def structured(self):
        from knowledge.store import Library, available
        return Library(self.directory.parent) if available(self.directory.parent) else None

    def lookup(self, identity):
        library = self.structured()
        if library:
            ref = dict(owner=self.role, id=identity) if isinstance(identity, str) else identity
            return library.record(ref, self.role)
        if isinstance(identity, dict):
            if identity.get('owner') != self.role:
                raise PermissionError('Method belongs to another role')
            version = identity.get('method_version')
            identity = identity['id']
        else:
            version = None
        entry = next((row for row in self.entries() if row['id'] == identity), None)
        if entry is None:
            raise PermissionError('Method not owned by this role; ask global to consult the owner')
        if version and version != entry['method_version']:
            raise ValueError('Stale experience version')
        return entry

    def tags(self, stage):
        library = self.structured()
        if library:
            return library.tags(self.role, stage)
        return sorted({tag for entry in self.entries() if not entry.get('stages') or stage in entry['stages']
            for tag in entry.get('tags', [])})

    def entries(self):
        library = self.structured()
        if library:
            index = library.index()
            return [library.record(index['entries'][key]['ref'], self.role, index)
                for key in index['postings']['owner'].get(self.role, [])]
        result = read(self.directory / 'catalog.json')['methods']
        result += [read(path) for path in sorted((self.directory / 'learned').glob('*/record.json'))]
        for entry in result:
            if entry['id'] in MIGRATION_TYPES:
                entry['attachment_type'] = MIGRATION_TYPES[entry['id']]
            entry.setdefault('method_version', entry.get('source_code_sha256') or object_hash(entry))
            entry.setdefault('failures', [])
            entry.setdefault('cross_references', [])
        if any(row['owner'] != self.role for row in result):
            raise ValueError('Cross-role memory contamination')
        return result

    def query(self, stage, symptoms, attachment_type, evidence_hash, offset=0, excluded=None, conceptual=False):
        library = self.structured()
        if library:
            return library.query(self.role, stage, symptoms, attachment_type, evidence_hash, offset, excluded, conceptual=conceptual)
        if self.role != 'global' and OWNERS.get(stage) != self.role:
            raise PermissionError('Cannot query another role stage')
        if type(offset) is not int or offset < 0 or offset % 5:
            raise ValueError('Offset must be a nonnegative multiple of 5')
        key = object_hash(['structured_lexical_v2', stage, sorted(symptoms), attachment_type, evidence_hash, offset, conceptual])
        cache = self.directory / 'queries' / (key + '.json')
        usage_path = self.directory / 'retrieval_usage.json'
        usage = read(usage_path) if usage_path.exists() else dict(queries=0, cache_hits=0, relevant_hits=0)
        usage['queries'] += 1
        if cache.exists():
            usage['cache_hits'] += 1
            save(usage_path, usage)
            return dict(read(cache), cached=True)
        ranked = []
        for entry in self.entries():
            if entry.get('stages') and stage not in entry['stages']:
                continue
            related_rectangle = entry['id'] == 'rectangular_relation_and_fit' and attachment_type == 'rectangular_block_in_fixed_recess'
            if not conceptual and entry.get('attachment_type') not in (None, attachment_type) and not related_rectangle:
                continue
            if related_rectangle:
                entry = dict(entry, transfer_warning='Conceptual rectangular constraints only: generated A is now the block and fixed B is the recess. Use the new adapter; do not replay historical cavity or pose constants.')
            if not conceptual and entry.get('operation') in ('bore', 'precision', 'scaled_precision', 'localize_missing', 'localize_existing') and attachment_type != 'round_bore_shaft':
                continue
            score, explanation = relevance(symptoms, entry)
            if not score:
                continue
            ranked.append((score, dict(entry, retrieval_explanation=explanation)))
        ranked.sort(key=lambda item: (-item[0], item[1]['id']))
        selected = [dict(id=entry['id'], owner=self.role, stages=entry.get('stages', []),
            summary=entry.get('reminder', entry.get('description', entry.get('conditions', '')))[:900],
            conditions=entry.get('conditions'), exclusions=entry.get('exclusions'),
            maturity=entry.get('maturity'), executable=entry.get('executable', False),
            case_specific=entry.get('case_specific', False), method_version=entry['method_version'],
            match_explanation=entry['retrieval_explanation']) for _, entry in ranked[offset:offset + 5]]
        if conceptual:
            for row in selected:
                row.update(executable=False, applicability_confirmed=False,
                    transfer_warning='Conceptual reference only; rederive current geometry, never replay another attachment blindly.')
        result = dict(methods=selected, total_relevant=len(ranked),
            next_offset=offset + 5 if offset + 5 < len(ranked) else None, evidence_hash=evidence_hash)
        usage['relevant_hits'] += len(selected)
        save(usage_path, usage)
        save(cache, result)
        return dict(result, cached=False)

    def detail(self, identity, case_offset=0):
        if type(case_offset) is not int or case_offset < 0 or case_offset % 5:
            raise ValueError('Case offset must be a nonnegative multiple of five')
        entry = self.lookup(identity)
        result = {key: value for key, value in entry.items() if key not in ('code_path', 'source', 'evidence', 'validation_session', 'program_relative')}
        result['evidence_reference'] = {key: value for key, value in entry.get('evidence', {}).items()
            if key in ('attempt', 'references', 'hard_pass', 'run', 'session', 'code_sha256')}
        result['source_reference'] = dict(path=entry.get('source'), sha256=entry.get('source_sha256'))
        code = entry.get('code_path')
        library = self.structured()
        if library and entry.get('program_relative'):
            code = library.path(entry['program_relative'])
            if object_hash(Path(code).read_text()) != entry['program_hash']:
                raise ValueError('Archived method implementation changed')
        if library:
            index = library.index()
            for field in ('case_ids', 'failures', 'validation_receipts'):
                result.pop(field, None)
            case_ids = list(reversed(entry['case_ids']))[case_offset:case_offset + 5]
            result['case_evidence'] = [read(library.path(index['cases'][case_id])) for case_id in case_ids]
            result['total_cases'] = len(entry['case_ids'])
            result['case_offset'] = case_offset
            result['next_case_offset'] = case_offset + 5 if case_offset + 5 < len(entry['case_ids']) else None
            result['failure_count'] = len(entry.get('failures', []))
            result['records_read'] = 1 + len(result['case_evidence'])
            result['experience_records_read'] = 1
            result['content_hash'] = object_hash(entry)
            from knowledge.schema import reference
            result['ref'] = reference(entry)
        if code and Path(code).is_file():
            if digest(code) != entry.get('source_code_sha256', entry.get('code_sha256')):
                raise ValueError('Method implementation changed')
            geometry_example = self.role == 'mm' and entry.get('evidence', {}).get('geometry_reasoning') is True
            if not entry.get('case_specific') or geometry_example:
                result['code'] = Path(code).read_text()[:16000]
                if geometry_example:
                    result['code_usage'] = 'Unverified MM geometric example, not an executable repair. Re-derive every parameter from current visible inputs; fixed independent checks and MM/global review remain required. No hidden-shape success certified.'
            else:
                result['code_withheld'] = 'Historical case constants must be re-derived from current evidence, not replayed.'
        return result

    def remember(self, entry, evidence, code=None):
        library = self.structured()
        if library:
            return library.remember(self.role, entry, evidence, code)
        if entry.get('owner', self.role) != self.role:
            raise PermissionError('Cannot write another role memory')
        required = ('description', 'conditions', 'exclusions', 'tags')
        if any(not entry.get(key) for key in required):
            raise ValueError('Experience needs description, conditions, exclusions and symptoms')
        key = object_hash([entry, evidence])[:20]
        record = dict(entry, id='experience_' + key, owner=self.role, evidence=evidence,
            maturity='provisional', executable=False, case_specific=True, method_version=object_hash([entry, evidence]),
            failures=[evidence] if evidence.get('hard_pass') is False else [], cross_references=entry.get('cross_references', []))
        if code is not None:
            program = self.directory / 'learned' / key / 'program.py'
            program.parent.mkdir(parents=True, exist_ok=True)
            program.write_text(code)
            record.update(code_path=str(program), code_sha256=digest(program))
        save(self.directory / 'learned' / key / 'record.json', record)
        return record

    def certify(self, identity, receipts, completed=False, case_ids=None):
        library = self.structured()
        if library:
            return library.certify(self.role, dict(owner=self.role, id=identity), receipts, completed, case_ids)
        path = self.directory / 'learned' / identity.removeprefix('experience_') / 'record.json'
        record = read(path)
        if not receipts or any(not row.get('hard_pass') or row.get('review_status') != 'accepted' for row in receipts):
            raise ValueError('Independent checks and recorded review required')
        record['maturity'] = 'validated_on_completed_case' if completed else 'stage_validated'
        record['validation_receipts'] = [row['artifact_hash'] for row in receipts]
        profiles = sorted({row['acceptance_profile'] for row in receipts if row.get('acceptance_profile')})
        if profiles:
            record['validation_profiles'] = profiles
            record['strict_assembly_certified'] = False
            record['validation_limitation'] = 'Exploratory-profile validation; completion does not certify strict geometry or GT recovery.'
        save(path, record)
        return record
