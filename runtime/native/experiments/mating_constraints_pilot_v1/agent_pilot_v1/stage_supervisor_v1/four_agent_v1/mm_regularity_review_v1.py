import copy

from common import object_hash
import workflow_contracts_v1 as contracts


POLICY = 'mm_regularity_review_v1'
SCHEMA = contracts.closed(dict(
    applicability=contracts.field('string', enum=['supported', 'uncertain', 'not_applicable']),
    visible_basis=contracts.EVIDENCE,
    completion_match=contracts.field('string', enum=['consistent', 'deviates', 'uncertain']),
    comparison=contracts.EVIDENCE,
    decision=contracts.field('string', enum=['keep', 'correct', 'diagnose'])))
INSTRUCTIONS = '''MM regularity review is part of the existing MM review_stage and global MM approve_handoff, not a new stage or model request. Both agents must independently include body_assessment.regularity_review={applicability:"supported"|"uncertain"|"not_applicable",visible_basis:"observed A support or why no regular prior applies",completion_match:"consistent"|"deviates"|"uncertain",comparison:"actual current completion versus that hypothesis, including why correction is or is not needed",decision:"keep"|"correct"|"diagnose"}.
Before initial generation, consider reflection/end symmetry, repeated openings and spacing, parallel edges, constant width/thickness and planar continuity from visible A. Include a relevant supported regularity in your own prompt when useful. A short prompt is not a reason to omit the decisive shape relation.
At review, actively compare the actual generated occluded region with the best-supported regular continuation. For example, a straight constant-width strip with a rounded visible end and repeated openings warrants evaluating a symmetric rounded-end continuation against a generated squared, folded or layered end. Do not invent a fixed axis, hidden length, hole count, location or radius; a single rounded end alone does not prove bilateral symmetry. Distinguish a useful geometric hypothesis from recovered hidden truth. Real asymmetry and unsupported symmetry must remain possible.
This clarifies UNKNOWN/local_detail guidance: missing hidden GT is not a reason to skip geometric reasoning. A strongly supported regular continuation may justify correction without proving the exact hidden shape. End contour, face folding, thickness and opening arrangement are structural comparisons, not merely color or small seam uncertainty. If you judge a supported relation violated, choose correct (or diagnose when safe repair evidence is still missing), reject the current MM, and use the existing geometry_prior/agent_geometry_v1 route rather than approve and defer the defect to TRELLIS. Do not classify an acknowledged structural deviation as local_detail just to proceed. Conversely, uncertain symmetry alone must not force rejection, mirroring, a new hole or regeneration; keep is allowed with an explicit evidence-based comparison.
MM owns the proposal and repair decision. Global must independently compare observed A and current MM at the existing handoff, not just copy MM's approval. A global rejection should send a concrete regularity discrepancy and correction suggestion through existing recovery actions; it must not silently edit geometry. Global's B-informed guidance remains separately audited; raw B/GT are never supplied to MM, and B alone is not proof of hidden A symmetry.
For correct, use classification=main_shape_defect and repair_action=mm_geometry_prior; reject the current result first. For diagnose, use classification=unresolved and repair_action=diagnose_geometry; reject pending targeted evidence. For keep, repair_action=none and an explicit comparison are required. An unsupported adapter is a reason to diagnose, not force a stock shape. Existing regeneration and recovery budgets are unchanged. CPU correction does not add a GPU generation. A corrected image must receive its own independent checks and fresh MM/global review before TRELLIS; choosing correction is not execution or acceptance. No extra routine diagnostic is required when the existing images suffice.'''


def binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS), schema_sha256=object_hash(SCHEMA),
        decision_owner='mm_and_global', additional_requests_required=False, automatic_geometry_edit=False)


def enabled(state):
    record = state.spec.get('workflow_convergence_v1', {}).get(POLICY)
    if record is None:
        return False
    if record != binding():
        raise ValueError('Frozen MM regularity review changed')
    return True


def extend_schema(state, role, action, fields):
    stage = (state.data.get('pending') or {}).get('stage') if action == 'approve_handoff' else state.next_stage()
    if not enabled(state) or stage != 'mm' or (role, action) not in (
            ('mm', 'review_stage'), ('global', 'approve_handoff')):
        return
    body = fields['body_assessment']
    body['properties']['regularity_review'] = copy.deepcopy(SCHEMA)
    body['required'].append('regularity_review')


def validate(value, accepting):
    path = 'body_assessment.regularity_review'
    record = value.get('regularity_review')
    contracts.validate(record, SCHEMA, path)
    for key in ('visible_basis', 'comparison'):
        if not record[key].strip():
            raise contracts.ContractError(path + '.' + key, 'Explain the current visible evidence.', contracts.EVIDENCE)
    decision = record['decision']
    if record['applicability'] == 'supported' and record['completion_match'] == 'deviates' and decision == 'keep':
        raise contracts.ContractError(path + '.decision',
            'A supported regularity deviation requires correction or targeted diagnosis, not local-detail approval.', SCHEMA)
    if decision == 'correct' and (record['applicability'] != 'supported' or record['completion_match'] != 'deviates'):
        raise contracts.ContractError(path + '.decision',
            'Geometric correction requires a supported relation and a stated deviation; do not force symmetry.', SCHEMA)
    expected = {'keep': ('none', None), 'correct': ('mm_geometry_prior', 'main_shape_defect'),
        'diagnose': ('diagnose_geometry', 'unresolved')}[decision]
    regeneration = decision == 'correct' and value.get('repair_action') == 'targeted_regeneration'
    if regeneration and (not isinstance(value.get('repair_reason'), str) or not value['repair_reason'].strip()):
        raise contracts.ContractError(path + '.decision',
            'Explain why supported geometric correction is unsuitable before requesting regeneration.', SCHEMA)
    if (value.get('repair_action') != expected[0] and not regeneration) or (expected[1] and value.get('classification') != expected[1]):
        raise contracts.ContractError(path + '.decision',
            'Make classification and repair_action agree with the explicit regularity decision.', SCHEMA)
    if accepting and decision != 'keep':
        raise contracts.ContractError(path + '.decision',
            'Reject the current MM before correction or diagnosis; a proposed repair is not a passed result.', SCHEMA)
    return copy.deepcopy(record)
