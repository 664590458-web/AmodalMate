import copy
import json
from collections import Counter

import collaboration
from common import object_hash, save
from knowledge.routing import retrieved_current


POLICY = 'workflow_efficiency_v1'
REFERENCE = '$snapshot_ref'
INSTRUCTIONS = '''Lossless snapshot layout: snapshot contains the usual state. A {"$snapshot_ref":"sN"} means the exact value in shared_values.sN in THIS SAME message. Resolve these local references without another tool call. Nothing is omitted; images, original instructions and independent checks are unchanged. action_readiness is controller-derived API guidance, not approval or a geometry decision. Only review an awaiting_review artifact using its current token. Use the distinct evidence lists for rework versus forwarding; preflight ids are not rework or forwarding ids. Keep collaboration prose fields within the stated 400-character limit; never drop substantive uncertainty to make an approval pass. Do not reinterpret failed measurements or skip a review to save time.'''


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def pack(value, minimum=1000):
    counts = Counter()

    def count(node):
        if isinstance(node, dict) and REFERENCE in node:
            raise ValueError('Reserved snapshot reference field')
        if isinstance(node, (dict, list, str)):
            serialized = encode(node)
            if len(serialized) >= minimum:
                counts[serialized] += 1
        if isinstance(node, dict):
            for child in node.values():
                count(child)
        elif isinstance(node, list):
            for child in node:
                count(child)

    count(value)
    identities, shared = {}, {}

    def children(node):
        if isinstance(node, dict):
            return {key: visit(child) for key, child in node.items()}
        if isinstance(node, list):
            return [visit(child) for child in node]
        return node

    def visit(node):
        serialized = encode(node) if isinstance(node, (dict, list, str)) else None
        if serialized is not None and counts[serialized] > 1:
            if serialized not in identities:
                identity = 's' + str(len(identities))
                identities[serialized] = identity
                shared[identity] = children(node)
            return {REFERENCE: identities[serialized]}
        return children(node)

    snapshot = visit(value)
    return dict(format=POLICY, snapshot=snapshot, shared_values=shared)


def unpack(envelope):
    def expand(node, active=()):
        if isinstance(node, dict):
            if REFERENCE in node:
                if set(node) != {REFERENCE}:
                    raise ValueError('Ambiguous snapshot reference')
                identity = node[REFERENCE]
                if identity in active:
                    raise ValueError('Cyclic snapshot reference')
                return expand(envelope['shared_values'][identity], active + (identity,))
            return {key: expand(child, active) for key, child in node.items()}
        if isinstance(node, list):
            return [expand(child, active) for child in node]
        return node

    if envelope['format'] != POLICY:
        raise ValueError('Unknown snapshot encoding')
    return expand(envelope['snapshot'])


def readiness(state, role, body):
    current = body.get('current_attempt') or {}
    visible_attempts = {row['id'] for row in body.get('stages', {}).values() if row}
    visible_diagnostics = {row['id'] for row in body.get('diagnostics', []) if 'id' in row}
    visible_diagnostics.update(row['id'] for row in body.get('forwarded_evidence', []))
    visible_diagnostics.update(row['id'] for row in body.get('task_card_available_evidence', [])
        if row.get('kind') == 'diagnostic')
    completed = {row['id'] for row in state.data['diagnostics'] if row['status'] == 'completed'}
    rework = {row['id'] for row in state.data['attempts'] + state.data['diagnostics']}
    result = dict(advisory_only=True,
        collaboration_text_max_characters=400,
        text_policy='Write concise complete reasons; no automatic truncation, approval or threshold relaxation.',
        rework_evidence_ids=sorted((visible_attempts | visible_diagnostics) & rework),
        forwarding_diagnostic_ids=sorted(visible_diagnostics & completed),
        evidence_note='Use current evidence. Region/preflight ids are not accepted as rework or forwarded diagnostics.',
        own_memory_retrieved_current=retrieved_current(state, role),
        novel_execution_requires_current_memory=True,
        review=dict(available=current.get('status') == 'awaiting_review', stage=current.get('stage'),
            token=current.get('artifact_hash') if current.get('status') == 'awaiting_review' else None))
    visible_regions = {row['region_id'] for row in body.get('regions', []) if 'region_id' in row}
    if body.get('region_proposal'):
        visible_regions.add(body['region_proposal']['region_id'])
    result['repair_approvals'] = []
    for region in state.data['regions']:
        if region['region_id'] not in visible_regions:
            continue
        try:
            plan = collaboration.validate_plan(state, region)
            record = dict(region_id=region['region_id'], status=region['status'], current_contract=True,
                plan_id=plan['plan_id'], validation=plan['validation'])
        except ValueError as error:
            record = dict(region_id=region['region_id'], status=region['status'],
                current_contract=False, reason=str(error))
        result['repair_approvals'].append(record)
    result['repair_rule'] = 'An old approved label alone is insufficient. A current joint plan/region approval is required; revise with evidence through propose_region/review_region, without resetting or accepting historical attempts.'
    if body.get('stage') == 'repair' and current.get('status') == 'awaiting_review':
        region = next((row for row in state.data['regions'] if row['region_id'] == current.get('region_id')), None)
        if region and region['region_id'] in visible_regions:
            result['review']['repair_assessment_fields'] = ['plan_id', 'checks', 'preservation', 'reason']
            result['review']['validation_keys'] = region.get('repair_plan', {}).get('validation', [])
    if body.get('stage') == 'assembly':
        result['comparison_fields'] = ['baseline_version', 'structure', 'fit', 'recommendation', 'reason', 'evidence_ids']
    return result


class EfficiencyMixin:
    def snapshot(self, role):
        messages = super().snapshot(role)
        if self.state.spec.get(POLICY) != dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS)):
            raise ValueError('Explicit frozen workflow efficiency policy required')
        if role not in ('global', 'assembly'):
            return messages
        original = messages[1]['content'][0]['text']
        body = json.loads(original)
        body['action_readiness'] = readiness(self.state, role, body)
        from full_current_context_v1 import enabled
        if enabled(self.state):
            delivered = copy.deepcopy(messages)
            delivered[1]['content'][0]['text'] = encode(body)
            return delivered
        packed = pack(body)
        if unpack(packed) != body:
            raise ValueError('Lossless snapshot round-trip failed')
        delivered = copy.deepcopy(messages)
        delivered[0]['content'] += '\n' + INSTRUCTIONS
        delivered[1]['content'][0]['text'] = encode(packed)
        if delivered[1]['content'][1:] != messages[1]['content'][1:]:
            raise ValueError('Image inputs must not change')
        transaction = self.state.data['transactions'][-1]['id'] if self.state.data['transactions'] else -1
        save(self.state.directory / 'efficiency_context' / ('%04d_%s.json' % (transaction, role)),
            dict(role=role, transaction=transaction, original_text_characters=len(original),
                delivered_text_characters=len(delivered[1]['content'][0]['text']),
                original_system_characters=len(messages[0]['content']), delivered_system_characters=len(delivered[0]['content']),
                image_count=len(messages[1]['content']) - 1, images_identical=True, original_fields_preserved=True,
                lossless_round_trip=True, shared_values=len(packed['shared_values']),
                original_hash=object_hash(json.loads(original)), enriched_hash=object_hash(body),
                packed_hash=object_hash(packed)))
        print(encode(dict(event='lossless_context', role=role, transaction=transaction,
            original_chars=len(original), delivered_chars=len(delivered[1]['content'][0]['text']),
            images_unchanged=True)), flush=True)
        return delivered
