from common import OWNERS, object_hash
from knowledge.lookup import tokens
from knowledge.schema import ALIASES, ISSUES, applicable, canonical, identity, score


CATALOG_VERSION = 'lossless_method_catalog_v1'
MATURITY_ORDER = {'completed_run_validated': 2, 'stage_validated': 1, 'provisional': 0}


def build_catalog(index, records):
    records = {identity(record): record for record in records}
    entries, duplicates, programs = {}, {}, {}
    for key, entry in sorted(index['entries'].items()):
        record = records[key]
        if object_hash(record) != entry['content_hash']:
            raise ValueError('Catalog source content changed: ' + key)
        explicit = list(entry.get('issue_codes', []))
        words = tokens(' '.join(str(record.get(field, ''))
            for field in ('description', 'conditions', 'procedure', 'reminder', 'tags')))
        inferred = sorted(code for code, aliases in ISSUES.items() if code not in explicit
            and any(len(tokens(alias)) >= 2 and tokens(alias) <= words for alias in [code, *aliases]))
        signature = object_hash({name: value for name, value in record.items()
            if name not in ('id', 'method_version', 'aliases')})
        duplicates.setdefault(signature, []).append(key)
        if record.get('program_hash'):
            programs.setdefault(record['owner'] + ':' + record['program_hash'], []).append(key)
        entries[key] = dict(ref=entry['ref'], content_hash=entry['content_hash'], owner=entry['owner'],
            stages=entry['stages'], purpose=entry['record_kind'], maturity=entry['maturity'],
            explicit_issues=explicit, inferred_issues=inferred, inference_is_not_evidence=True,
            conditions=record.get('conditions'), exclusions=record.get('exclusions'),
            limitations=record.get('validation_summary', {}).get('limitations', []),
            failure_lessons=record.get('validation_summary', {}).get('failure_lessons', []))
    return dict(version=CATALOG_VERSION, source_revision=object_hash(index), entries=entries,
        duplicate_groups=[dict(signature=signature, members=members) for signature, members in sorted(duplicates.items())
            if len(members) > 1],
        similar_program_groups=[dict(program=program, members=members, automatic_merge=False)
            for program, members in sorted(programs.items()) if len(members) > 1],
        original_records_modified=False, validation_promoted=False)


def visible_context_issues(packet):
    issues = set()
    for defect in packet.get('defects', {}).values():
        if defect.get('evidence_withheld') or defect.get('closed_at'):
            continue
        definition = defect.get('definition') or {}
        for field in ('category', 'kind'):
            value = definition.get(field)
            if value in ALIASES:
                issues.add(ALIASES[value])
    checks = packet.get('independent_checks') or {}
    for name, value in checks.items() if isinstance(checks, dict) else []:
        failed = value is False or isinstance(value, dict) and (value.get('passed') is False or value.get('hard_pass') is False)
        if failed and name in ALIASES:
            issues.add(ALIASES[name])
    return sorted(issues)


def query(library, owner, stage, symptoms, attachment_type, evidence_hash, offset=0,
          excluded=None, routing=False, conceptual=False, index=None, context_issues=None):
    if type(offset) is not int or offset < 0 or offset % 5:
        raise ValueError('Offset must be a nonnegative multiple of five')
    if routing and owner != 'global':
        raise PermissionError('Only global can route across role libraries')
    if not routing and owner != 'global' and OWNERS.get(stage) != owner:
        raise PermissionError('Cannot query another role stage')
    index = library.index() if index is None else index
    view = library.organization_view(index) if hasattr(library, 'organization_view') else None
    organized = bool(view and view['mode'] == 'ranked' and not routing)
    symptoms = canonical(list(symptoms) + list(context_issues or []) if organized else symptoms)
    candidates = set()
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
    excluded_keys = set()
    for ref in excluded or []:
        key = identity(ref)
        entry = index['entries'].get(key)
        if entry and (ref.get('content_hash') == entry['content_hash'] or
                ref.get('method_version') == entry['method_version']):
            excluded_keys.add(key)
    duplicate_members = {}
    if organized:
        for group in view['catalog']['duplicate_groups']:
            members = [key for key in group['members'] if key in index['entries'] and
                view['catalog']['entries'][key]['content_hash'] == index['entries'][key]['content_hash']]
            if excluded_keys.intersection(members):
                excluded_keys.update(members)
            for key in members:
                duplicate_members[key] = members
    ranked = []
    for key in candidates:
        entry = index['entries'][key]
        matches = applicable(entry, None if routing else stage, attachment_type)
        if conceptual:
            matches = not entry.get('stages') or stage in entry['stages']
        if not matches or key in excluded_keys:
            continue
        strength, explanation = score(symptoms, entry)
        if strength:
            ranked.append((strength, key, explanation))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    safety = []
    if organized:
        ranked.sort(key=lambda row: (-row[0], -MATURITY_ORDER.get(index['entries'][row[1]]['maturity'], 0), row[1]))
        grouped, seen = [], set()
        for row in ranked:
            key = row[1]
            if index['entries'][key]['record_kind'] in ('warning', 'policy'):
                safety.append(index['entries'][key]['ref'])
            if key not in seen:
                grouped.append(row)
                seen.update(duplicate_members.get(key, [key]))
        ranked = grouped
    selected, directions = [], set()
    for strength, key, explanation in ranked[offset:]:
        entry = index['entries'][key]
        if routing:
            target_stage = next(iter(entry['owner_stages']), None)
            direction = (entry['owner'], target_stage)
            if direction not in directions and len(directions) >= 3:
                continue
            directions.add(direction)
            row = dict(ref=entry['ref'], owner=entry['owner'], target_stage=target_stage,
                issue_codes=entry['issue_codes'], record_kind=entry['record_kind'], observed_stage=stage,
                match_explanation=explanation, cause_confirmed=False, current_evidence_required=True)
        else:
            fields = ('id', 'owner', 'stages', 'summary', 'conditions', 'exclusions', 'maturity',
                'executable', 'case_specific', 'method_version', 'record_kind', 'issue_codes', 'applicability_notice')
            row = {name: entry[name] for name in fields if name in entry}
            for name in ('summary', 'conditions', 'exclusions', 'applicability_notice'):
                if name in row and isinstance(row[name], str):
                    row[name] = row[name][:160 if name == 'summary' else 120]
            row.update(linked_methods=len(entry.get('links', [])), details_required=True,
                match_explanation=explanation[:160])
        if conceptual:
            row.update(executable=False, applicability_confirmed=False,
                transfer_warning='Conceptual reference from another or unconfirmed attachment context; rederive current geometry and use a new verified proposal, not old coordinates or automatic replay.')
        if organized:
            metadata = view['catalog']['entries'].get(key)
            if metadata and metadata['content_hash'] == entry['content_hash']:
                row['classification'] = dict(explicit=metadata['explicit_issues'], inferred=metadata['inferred_issues'],
                    inferred_labels_do_not_confirm_applicability=True)
            row.update(rank_reason='Existing relevance score; validation maturity only breaks equal relevance ties.',
                duplicate_refs=[index['entries'][member]['ref'] for member in duplicate_members.get(key, [key])])
        selected.append(row)
        if len(selected) == 5:
            break
    result = dict(methods=selected, total_relevant=len(ranked),
        next_offset=offset + 5 if not routing and offset + 5 < len(ranked) else None,
        evidence_hash=evidence_hash, library_revision=object_hash(index), cached=False,
        query_cache_enabled=False, records_read=0, index_candidates_scored=len(candidates),
        lookup_limitation='Index matches are hypotheses, not causal findings, authorization or proof no other method exists.')
    if organized:
        result.update(organization_version=CATALOG_VERSION, safety_notices=safety,
            catalog_source_revision=view['catalog']['source_revision'])
    return result
