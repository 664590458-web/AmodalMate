import copy
import time

from common import ROLES, object_hash, read
from interface_access import ASSEMBLY_STAGES, b_available


BUNDLED_ACTIONS = ('approve_handoff', 'review_region', 'resume_specialist', 'consult_role', 'pause_task')
GOALS = {'mm': 'Complete occluded A from visible evidence; preserve RGB outside the mask.',
    'trellis': 'Recover supported A structure; distinguish valid topology from credible geometry.',
    'assembly': 'Preserve supported A structure and assess its fit with immutable B.',
    'global': 'Preserve supported A structure and assess fit with immutable B; distinguish workflow completion from recovery.'}


def region_failures(state):
    return [row for row in state.data.get('regions', []) if row.get('status') == 'preflight_rejected'
        and row.get('scope') == state.scope() and row.get('feedback_hash')
        and object_hash(row.get('feedback')) == row['feedback_hash']]


def evidence(state):
    records = {}
    for attempt in state.data['attempts']:
        if (state.data['current'][attempt['stage']] != attempt['id']
                or attempt['status'] in ('running', 'invalidated') or not attempt.get('artifact_hash')):
            continue
        records[attempt['id']] = dict(kind='attempt', stage=attempt['stage'], status=attempt['status'],
            artifact_hash=attempt['artifact_hash'], receipt_hash=object_hash(attempt.get('receipt')),
            hard_pass=attempt.get('receipt', {}).get('hard_pass'))
    for record in state.data['diagnostics']:
        if record['status'] != 'completed' or record['scope'] != state.scope() or not record.get('result_hash'):
            continue
        if object_hash(record['findings']) != record['result_hash']:
            continue
        records[record['id']] = dict(kind='diagnostic', stage=record['stage'],
            result_hash=record['result_hash'], scope=record['scope'],
            independently_verified=record.get('independently_verified', False))
    for row in region_failures(state):
        records[row['preflight_id']] = dict(kind='region_preflight', stage='repair', scope=row['scope'],
            model_hash=row['model_hash'], result_hash=row['feedback_hash'], status=row['status'])
    return records


def context(state):
    inputs = state.directory / 'inputs.json'
    return dict(scope=state.scope(), evidence_hash=object_hash(evidence(state)),
        spec_hash=state.data['spec_hash'], inputs_hash=object_hash(read(inputs)) if inputs.exists() else None)


def b_exposed(state):
    return (any(row['stage'] in ASSEMBLY_STAGES for row in state.data['attempts'])
        or any(row.get('B_available') for row in state.data['diagnostics'])
        or any(row['B_informed'] for row in state.data.get('task_cards', [])))


def text(value, name, limit=400):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError('Task card needs nonempty compact text: ' + name)
    return value.strip()


def references(value, records, required=False):
    if (not isinstance(value, list) or len(value) > 8
            or any(not isinstance(identity, str) for identity in value)
            or len(set(value)) != len(value) or (required and not value)):
        raise ValueError('Task card needs up to eight distinct evidence ids')
    if not set(value).issubset(records):
        raise ValueError('Task card evidence must be current inspected attempts, completed diagnostics or region preflight failures')
    return list(value)


def prepare(state, role, proposal):
    if role != 'global' or state.role() != 'global' or state.data['status'] != 'active':
        raise PermissionError('Only the scheduled global agent can update the task card')
    keys = {'expected_revision', 'confirmed', 'uncertain', 'obstacle', 'next_step', 'evidence_ids'}
    if not isinstance(proposal, dict) or set(proposal) != keys:
        raise ValueError('Task card requires exactly: ' + ', '.join(sorted(keys)))
    revisions = state.data.get('task_cards', [])
    revision = revisions[-1]['revision'] if revisions else 0
    if type(proposal['expected_revision']) is not int or proposal['expected_revision'] != revision:
        raise ValueError('Task card revision changed; read the current snapshot')
    records = evidence(state)
    normalized = dict(evidence_ids=references(proposal['evidence_ids'], records, required=True))
    for field in ('confirmed', 'uncertain'):
        entries = proposal[field]
        if not isinstance(entries, list) or len(entries) > 5:
            raise ValueError('Task card supports at most five ' + field + ' entries')
        normalized[field] = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {'text', 'evidence_ids'}:
                raise ValueError('Each task card claim needs text and evidence_ids')
            normalized[field].append(dict(text=text(entry['text'], field),
                evidence_ids=references(entry['evidence_ids'], records, required=field == 'confirmed')))
    normalized['obstacle'] = text(proposal['obstacle'], 'obstacle')
    step = proposal['next_step']
    if not isinstance(step, dict) or set(step) != {'owner', 'action', 'expected_check'} or step['owner'] not in ROLES:
        raise ValueError('Task card next_step needs owner, action and expected_check')
    normalized['next_step'] = dict(owner=step['owner'], action=text(step['action'], 'action'),
        expected_check=text(step['expected_check'], 'expected_check'))
    identities = set(normalized['evidence_ids'])
    for field in ('confirmed', 'uncertain'):
        for entry in normalized[field]:
            identities.update(entry['evidence_ids'])
    return dict(content=normalized, bindings={identity: records[identity] for identity in sorted(identities)},
        context=context(state), B_informed=b_exposed(state))


def publish(state, prepared):
    revisions = state.data.setdefault('task_cards', [])
    checksum = object_hash(prepared)
    if revisions and revisions[-1]['content_hash'] == checksum:
        return dict(status='task_card_unchanged', revision=revisions[-1]['revision'], new_evidence=False, new_information=False)
    record = dict(copy.deepcopy(prepared), revision=len(revisions) + 1, content_hash=checksum, updated_at=time.time())
    revisions.append(record)
    state.data['events'].append(dict(kind='task_card_updated', revision=record['revision'],
        content_hash=checksum, evidence_ids=sorted(prepared['bindings'])))
    state.commit()
    return dict(status='task_card_updated', revision=record['revision'], new_evidence=False, new_information=False)


def snapshot(state, role):
    result = dict(goal=GOALS[role], revision=0, status='not_initialized', confirmed=[], uncertain=[],
        obstacle=None, next_step=None, advisory_only=True)
    revisions = state.data.get('task_cards', [])
    if not revisions:
        return result
    record = revisions[-1]
    result['revision'] = record['revision']
    if record['B_informed'] and role != 'global' and not b_available(state, role):
        result['status'] = 'withheld_by_role_boundary'
        return result
    current = evidence(state)
    current_context = context(state)
    inputs_current = all(record['context'][key] == current_context[key] for key in ('spec_hash', 'inputs_hash'))
    fresh = record['context'] == current_context
    result.update(status='current' if fresh else 'needs_refresh', B_informed=record['B_informed'])
    for field in ('confirmed', 'uncertain'):
        for entry in record['content'][field]:
            valid = inputs_current and (all(current.get(identity) == record['bindings'][identity]
                for identity in entry['evidence_ids']) if entry['evidence_ids'] else fresh)
            if valid or role == 'global':
                result[field].append(dict(entry, current=valid,
                    sources={identity: record['bindings'][identity] for identity in entry['evidence_ids']}))
    if fresh or role == 'global':
        result['obstacle'] = dict(text=record['content']['obstacle'], current=fresh,
            evidence_ids=record['content']['evidence_ids'])
        step = record['content']['next_step']
        if role == 'global' or role == step['owner']:
            result['next_step'] = dict(step, current=fresh)
    return result
