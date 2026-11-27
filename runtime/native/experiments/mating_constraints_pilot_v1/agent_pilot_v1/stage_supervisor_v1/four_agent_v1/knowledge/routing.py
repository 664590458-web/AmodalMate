from common import OWNERS, object_hash
from knowledge.schema import reference
from knowledge.store import Library, available


FEEDBACK_ACTIONS = {'read_method', 'return_advice', 'review_stage', 'escalate', 'remember_experience', 'pause_task'}


def evidence_key(state):
    from task_card import region_failures
    diagnostics = [(row['id'], row.get('scope'), row.get('result_hash')) for row in state.data['diagnostics']
        if row.get('status') == 'completed']
    failures = [(row['preflight_id'], row['feedback_hash']) for row in region_failures(state)]
    return object_hash([state.scope(), diagnostics, failures]) if failures else object_hash([state.scope(), diagnostics])


def retrieved_current(state, role):
    return any(row.get('role') == role and row.get('scope') == state.scope()
        and row.get('kind') in (None, 'query', 'direct') for row in state.data['retrievals'])


def excluded(state, role=None):
    scope = evidence_key(state)
    latest = {}
    for row in state.data['retrievals']:
        if row.get('kind') == 'method_feedback' and row.get('evidence_key') == scope and (role is None or row['role'] == role):
            latest[object_hash(row['ref'])] = row
    return [row['ref'] for row in latest.values() if row['disposition'] in ('inapplicable', 'failed')]


def lookup(controller, symptoms, observed_stage=None):
    if observed_stage is not None and observed_stage not in OWNERS:
        raise ValueError('Unknown observation stage')
    if not available(controller.memory_root):
        return dict(methods=[], enabled=False, new_evidence=False, new_information=False)
    result = Library(controller.memory_root).query('global', observed_stage, symptoms,
        controller.state.spec['attachment_type'], evidence_key(controller.state), excluded=excluded(controller.state), routing=True)
    return dict(result, global_confirmation_required=True, new_evidence=False, new_information=False)


def suggestion(controller):
    pending = controller.state.data.get('pending') or {}
    symptoms = pending.get('symptoms', [])
    stage = pending.get('from_stage', pending.get('stage'))
    if not symptoms and stage:
        attempt = controller.state.latest(stage)
        symptoms = (attempt or {}).get('review', {}).get('symptoms', [])
    if not symptoms:
        return None
    return lookup(controller, symptoms, stage)


def consultation(controller, target, args):
    refs = args.get('method_refs', [])
    if not isinstance(refs, list) or len(refs) > 5:
        raise ValueError('Consultation accepts up to five experience references')
    library = controller.memory(target).structured()
    if refs and library is None:
        raise ValueError('Versioned references require the structured library')
    resolved = [library.validate_ref(ref, target) for ref in refs]
    if len({object_hash(ref) for ref in resolved}) != len(resolved):
        raise ValueError('Duplicate consultation references')
    target_stage = args.get('target_stage')
    if target_stage is not None and OWNERS.get(target_stage) != target:
        raise PermissionError('Consult only a stage owned by the recipient')
    if resolved and target_stage is None:
        row = library.index()['entries'][target + ':' + resolved[0]['id']]
        target_stage = next(iter(row['owner_stages']), None)
    for ref in resolved:
        record = library.record(ref, target)
        if target_stage and record.get('stages') and target_stage not in record['stages']:
            raise ValueError('Experience does not apply to the consultation stage')
    return resolved, target_stage


def prepare_feedback(controller, role, values):
    if not isinstance(values, list) or len(values) > 5:
        raise ValueError('Attach at most five method feedback items')
    state = controller.state
    evidence = {row['id'] for row in state.data['attempts'] if row.get('status') not in ('running', 'invalidated')}
    evidence |= {row['id'] for row in state.data['diagnostics'] if row.get('status') == 'completed' and row.get('scope') == state.scope()}
    prepared = []
    for value in values:
        if set(value) != {'ref', 'disposition', 'reason', 'evidence_ids'}:
            raise ValueError('Feedback needs ref, disposition, reason and evidence_ids')
        if value['disposition'] not in ('applicable', 'inapplicable', 'failed', 'succeeded', 'needs_evidence'):
            raise ValueError('Unknown method feedback disposition')
        if not isinstance(value['reason'], str) or not value['reason'].strip():
            raise ValueError('Feedback needs a reason')
        if not value['evidence_ids'] or not set(value['evidence_ids']).issubset(evidence):
            raise ValueError('Feedback must cite recorded current evidence')
        record = controller.memory(role).lookup(value['ref'])
        prepared.append(dict(kind='method_feedback', role=role, scope=state.scope(),
            evidence_key=evidence_key(state), ref=reference(record), disposition=value['disposition'],
            reason=value['reason'], evidence_ids=value['evidence_ids'], certification=False))
    return prepared


def remember_reads(controller, role, result, kind='direct'):
    state = controller.state
    record = dict(role=role, scope=state.scope(), evidence_key=evidence_key(state),
        kind=kind, methods=[result['id']], method_ref=result.get('ref'), symptoms=[], offset=0, next_offset=None)
    if record not in state.data['retrievals']:
        state.data['retrievals'].append(record)
