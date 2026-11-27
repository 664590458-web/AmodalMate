import copy
import json
import math
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest, object_hash, read
from .diagnostic_delivery import DeliveryError

POLICY = 'scale_scope_v1'
PURPOSES = ('body_scale', 'body_orientation', 'feature_assignment', 'input_evidence')
FINDINGS = ('unresolved', 'scale_supported', 'global_mismatch', 'local_geometry_only', 'evidence_fault')
IMAGES = ('inputs/A_visible_white.png', 'inspection/scale_overlay.png')
TEXT = contracts.field('string', minLength=12, maxLength=1800)
IDS = contracts.field('array', minItems=1, maxItems=8, uniqueItems=True, items=contracts.NONEMPTY)
ASSESSMENT = contracts.closed(dict(finding=contracts.field('string', enum=list(FINDINGS)),
    evidence_ids=IDS, reason=TEXT))
QUESTION = contracts.closed(dict(purpose=contracts.field('string', enum=list(PURPOSES)),
    concern=TEXT, decision=TEXT, evidence_ids=IDS))
REVIEW = contracts.closed(dict(
    source_mesh_sha256=contracts.field('string', pattern='^[a-f0-9]{64}$'),
    source_observation_sha256=contracts.field('string', pattern='^[a-f0-9]{64}$'),
    visual_evidence=contracts.field('array', minItems=2, maxItems=2, uniqueItems=True,
        items=contracts.field('string', enum=list(IMAGES))),
    body_scale=contracts.field('string', enum=['supported', 'contradicted', 'uncertain']),
    body_alignment=contracts.field('string', enum=['supported', 'contradicted', 'uncertain']),
    feature_assignment=contracts.field('string', enum=['supported', 'body_only', 'wrong', 'uncertain']),
    support=TEXT, evidence_ids=IDS,
    unresolved_global=contracts.TEXTS,
    local_differences=contracts.field('array', maxItems=16, items=contracts.closed(dict(
        location=TEXT, difference=TEXT, evidence_ids=IDS,
        impact=contracts.field('string', enum=['local_only', 'scale_ambiguous', 'structural']),
        downstream_action=TEXT)))))
INSTRUCTIONS = '''EXPLICIT SCALE SCOPE: scale establishes a supported overall uniform physical scale and
body-to-observation correspondence, NOT precise hole shape or manufacturing fidelity. Keep independent
execution, positive finite scale, rigid observation transform, source binding and A-only permissions.
Inspect actual observed A and the current independent scale overlay. Body-only support is legitimate when
the visible body establishes scale and orientation and there is no contradictory reliable feature assignment;
unobserved or ambiguous local boundaries need not become mandatory landmarks. Wrong hole assignment,
gross body/proportion/orientation mismatch, insufficient overall scale evidence and missing images still block.
Do not accept from IoU alone; do not invent an IoU, pixel-error or feature-completeness threshold. Do not
confuse an internal bore shading transition with a visible aperture or a principal-face boundary.
Use scale_review: distinguish overall size/alignment and reliable assignment from located local hole/rim/
thickness differences. Local-only differences can accompany a supported scale and are delivered to later
interface/repair/visual review, not silently declared fixed. Structural or scale-ambiguous defects cannot pass.
Uniform scale and rigid camera pose cannot independently repair hole shape or wall thickness. Those local
differences do not justify repeated scale fitting; only a concrete within-scope question justifies a diagnostic.
Three computations form one group. Global explicitly classifies the responsibility before authorizing another
group. Changed residuals, new programs, issue IDs and rewritten explanations are not new decision progress.
Two groups with no changed supported responsibility stop more diagnosis on the same mesh and observation.
Review existing evidence, submit one supported changed calibration under EXISTING recovery limits, choose
evidence-led upstream recovery or stop unresolved. No forced geometry edit, automatic acceptance or reset.
Global resume uses scale_decision.route: review_current, submit_calibration, or diagnose. review_current
grants one evidence-bound re-review of the exact inspected artifact, no geometry or diagnostic execution.
A diagnostic fit is NOT a published scale artifact: submit calibration_proposal for independent recomputation
before reviewing that new pose/scale. Never accept a rejected old pose using images of a different fit.
Old unresolved diagnostic groups at policy migration require a responsibility decision, not a fresh allowance.
Downstream solidification, Boolean repairs, budgets, restoration limits and final visual criteria are unchanged.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Scale scope requires its exact frozen binding')
    from . import evidence_handoff, readonly_policy
    if not evidence_handoff.enabled(state) or not readonly_policy.enabled(state):
        raise ValueError('Scale scope requires bound evidence handoff and read-only recovery')
    return True


def active(state):
    return enabled(state) and state.next_stage() == 'scale'


def store(state):
    return state.data.setdefault('workflow', {}).setdefault(POLICY, dict(scopes={}))


def source_binding(state):
    import scale_calibration_v1 as calibration
    try:
        cleanup = state.latest('cleanup')
        root = calibration.state_root(state)
        result = calibration.source_binding(root)
        for name in (calibration.RAW, *calibration.INPUTS):
            if cleanup.get('files', {}).get(name) != digest(calibration.regular(root, name)):
                raise ValueError('Cleanup source or input changed: ' + name)
        return result
    except (OSError, KeyError, ValueError) as error:
        raise DeliveryError('Scale evidence binding fault: ' + str(error)) from error


def context_key(state):
    return object_hash(source_binding(state))


def current_store(state):
    key = context_key(state)
    return store(state)['scopes'].setdefault(key, dict(groups=[], active=None, route=None,
        reviewed_tokens=[], source=source_binding(state)))


def evidence(state, role, identities):
    from .evidence_handoff import authorized
    from .diagnostic_delivery import source
    from workflow_diagnostics_v1 import current_trial
    allowed = {row['id'] for row in state.data.get('attempts', [])
        if row.get('stage') in ('mm', 'trellis', 'cleanup', 'scale')
        and state.data['current'].get(row['stage']) == row['id']}
    for identity in identities:
        if identity in allowed:
            continue
        row = next((item for item in state.data.get('diagnostics', []) if item['id'] == identity), None)
        if (not row or row.get('B_available') is not False or not current_trial(state, row, 'trellis')
                or not authorized(state, role, row)):
            raise ValueError('Scale evidence must be current authorized A-only evidence: ' + identity)
        source(state, row)


def legacy_groups(state):
    from workflow_diagnostics_v1 import current_trial
    managed = {identity for group in current_store(state)['groups']
        for identity in group.get('diagnostics', [])}
    group = current_store(state).get('active') or {}
    managed.update(group.get('diagnostics', []))
    identities = [row['id'] for row in state.data.get('diagnostics', [])
        if row.get('stage') == 'scale' and row['id'] not in managed
        and current_trial(state, row, 'trellis')]
    data = current_store(state)
    data['legacy_diagnostics'] = sorted(set(data.get('legacy_diagnostics', [])) | set(identities))
    return data['legacy_diagnostics']


def decision_signatures(state):
    return sorted({group['assessment']['finding'] for group in current_store(state)['groups']
        if group.get('assessment') and group['assessment']['finding'] not in ('unresolved', 'evidence_fault')})


def stalled(state, assessment=None):
    data = current_store(state)
    groups = copy.deepcopy(data['groups'])
    if groups and assessment is not None and groups[-1].get('assessment') is None:
        groups[-1]['assessment'] = assessment
    misses = 0
    known = set()
    for group in groups:
        finding = (group.get('assessment') or {}).get('finding', 'unresolved')
        progressed = finding not in ('unresolved', 'evidence_fault') and finding not in known
        misses = 0 if progressed else misses + 1
        if finding not in ('unresolved', 'evidence_fault'):
            known.add(finding)
    return misses >= 2 or len(legacy_groups(state)) >= 3


def review_resume(state, arguments):
    return active(state) and (arguments.get('scale_decision') or {}).get('route') == 'review_current'


def rereview_allowed(state):
    if not active(state) or state.data.get('pending') or state.data.get('consultation'):
        return False
    attempt = state.latest('scale') or {}
    data = current_store(state)
    grant = data.get('route') or {}
    return (attempt.get('status') == 'rejected' and attempt.get('receipt', {}).get('hard_pass') is True
        and grant.get('route') == 'review_current' and grant.get('token') == attempt.get('artifact_hash')
        and attempt.get('artifact_hash') not in data['reviewed_tokens'])


def action_schema(state, role, action, schema):
    if not active(state):
        return schema
    result = copy.deepcopy(schema)
    fields, required = result['properties'], result['required']
    if action == 'review_stage':
        fields['scale_review'] = copy.deepcopy(REVIEW)
        fields['verdicts']['properties']['correspondence']['description'] = (
            'Supported overall uniform scale/body alignment and reliable assignment; not precise local hole fidelity.')
        required.append('scale_review')
    if action in ('diagnose', 'render_views', 'reinspect_stage'):
        fields['scale_question'] = copy.deepcopy(QUESTION)
        required.append('scale_question')
    if action == 'escalate':
        fields['scale_assessment'] = copy.deepcopy(ASSESSMENT)
        required.append('scale_assessment')
    if action == 'resume_specialist':
        routes = ['submit_calibration']
        attempt = state.latest('scale') or {}
        if (attempt.get('status') == 'rejected' and attempt.get('receipt', {}).get('hard_pass') is True
                and attempt.get('artifact_hash') not in current_store(state)['reviewed_tokens']):
            routes.insert(0, 'review_current')
        if not stalled(state):
            routes.append('diagnose')
        fields['scale_decision'] = contracts.closed(dict(
            route=contracts.field('string', enum=routes),
            assessment=copy.deepcopy(ASSESSMENT)))
        required.append('scale_decision')
        fields['diagnosis_only']['description'] = (
            'Required true for scale review_current/diagnose, false or omitted for submit_calibration. '
            'Does not bypass existing geometry recovery limits.')
    return result


def filter_actions(state, role, names):
    if not active(state) or role != 'trellis':
        return names
    if rereview_allowed(state) and 'review_stage' not in names:
        names.append('review_stage')
    data = current_store(state)
    group, route = data.get('active') or {}, (data.get('route') or {}).get('route')
    blocked = set()
    if route in ('review_current', 'submit_calibration') or stalled(state) or len(group.get('computations', [])) >= 3:
        blocked.update(('diagnose', 'render_views', 'reinspect_stage'))
    if route == 'review_current':
        blocked.update(('execute_stage', 'execute_known', 'work_bundle'))
    if route == 'diagnose':
        blocked.update(('execute_stage', 'execute_known', 'work_bundle'))
    return [name for name in names if name not in blocked]


def checked_review(state, report, accepting):
    contracts.validate(report, REVIEW, 'scale_review')
    bound = source_binding(state)
    if any(report[name] != value for name, value in bound.items()):
        raise ValueError('Scale review source hash is stale')
    attempt = state.latest('scale')
    if not attempt or attempt.get('dependencies', {}).get('cleanup') != state.data['current'].get('cleanup'):
        raise ValueError('Scale review requires current cleanup dependency')
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    import scale_calibration_v1 as calibration
    try:
        for name in (*IMAGES, calibration.RAW, *calibration.INPUTS, calibration.OBS + '/scale_only.json'):
            path = calibration.regular(root, name)
            if attempt.get('files', {}).get(name) != digest(path):
                raise ValueError('Current scale evidence missing or changed: ' + name)
        if calibration.source_binding(root) != bound:
            raise ValueError('Scale artifact does not use current cleanup and observation')
        from PIL import Image
        for name in IMAGES:
            with Image.open(root / name) as image:
                image.verify()
        transfer = read(root / calibration.OBS / 'scale_only.json')
        scale = transfer['scale_mm_per_model_unit']
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Scale must be positive and finite')
        if transfer['source_mesh_sha256'] != bound['source_mesh_sha256']:
            raise ValueError('Scale transfer source changed')
    except (OSError, KeyError, ValueError) as error:
        raise DeliveryError('Scale review evidence fault: ' + str(error)) from error
    for identities in [report['evidence_ids'], *[row['evidence_ids'] for row in report['local_differences']]]:
        evidence(state, 'trellis', identities)
    if accepting and (attempt.get('receipt', {}).get('hard_pass') is not True
            or report['body_scale'] != 'supported' or report['body_alignment'] != 'supported'
            or report['feature_assignment'] not in ('supported', 'body_only') or report['unresolved_global']
            or any(row['impact'] != 'local_only' for row in report['local_differences'])):
        raise ValueError('Unsupported overall scale, wrong assignment or structural contradiction cannot pass')
    return dict(report=copy.deepcopy(report), source=bound,
        images={name: attempt['files'][name] for name in IMAGES}, token=attempt['artifact_hash'], policy=binding())


def before_action(state, role, action, arguments):
    if not active(state):
        return None
    data = current_store(state)
    record = dict(action=action, scope=context_key(state), arguments=copy.deepcopy(arguments))
    if action == 'review_stage':
        record['review'] = checked_review(state, arguments.get('scale_review'), all(arguments['verdicts'].values()))
        record['rereview'] = (state.latest('scale') or {}).get('status') == 'rejected'
    if action in ('diagnose', 'render_views', 'reinspect_stage'):
        question = arguments.get('scale_question')
        contracts.validate(question, QUESTION, 'scale_question')
        evidence(state, role, question['evidence_ids'])
        if action not in filter_actions(state, role, [action]):
            raise ValueError('Scale diagnosis group is closed; global must decide responsibility, review or stop')
    if action == 'escalate':
        assessment = arguments.get('scale_assessment')
        contracts.validate(assessment, ASSESSMENT, 'scale_assessment')
        evidence(state, role, assessment['evidence_ids'])
    if action == 'resume_specialist':
        decision = arguments.get('scale_decision')
        if not decision or decision.get('route') not in ('review_current', 'submit_calibration', 'diagnose'):
            raise ValueError('Global must choose an explicit scale route')
        assessment = decision['assessment']
        contracts.validate(assessment, ASSESSMENT, 'scale_decision.assessment')
        evidence(state, role, assessment['evidence_ids'])
        route = decision['route']
        if route in ('review_current', 'diagnose') and arguments.get('diagnosis_only') is not True:
            raise ValueError('Scale evidence/review-only route requires diagnosis_only=true')
        if route == 'submit_calibration' and arguments.get('diagnosis_only'):
            raise ValueError('Calibration submission is not a read-only diagnosis')
        if route == 'diagnose' and (stalled(state, assessment) or assessment['finding'] in
                ('scale_supported', 'local_geometry_only', 'evidence_fault')):
            raise ValueError('Existing evidence needs a decision, not another precision-fitting group')
        if route == 'review_current':
            attempt = state.latest('scale') or {}
            if (attempt.get('status') != 'rejected' or attempt.get('receipt', {}).get('hard_pass') is not True
                    or attempt.get('artifact_hash') in data['reviewed_tokens']):
                raise ValueError('One global-authorized scope re-review per current inspected artifact')
    if action in ('execute_stage', 'execute_known', 'work_bundle'):
        if action not in filter_actions(state, role, [action]):
            raise PermissionError('Scale evidence-only route cannot execute or alter geometry/calibration')
    return record


def reserve(state, record):
    if not record or record['action'] not in ('diagnose', 'render_views', 'reinspect_stage'):
        return
    data = store(state)['scopes'][record['scope']]
    if data['active'] is None:
        data['active'] = dict(computations=[], diagnostics=[], assessment=None)
    group = data['active']
    transactions = state.data.get('transactions', [])
    identity = transactions[-1]['id'] if transactions else 'direct:' + str(len(group['computations']))
    if any(item['transaction'] == identity for item in group['computations']):
        raise ValueError('Scale computation already reserved; reconcile, never replay')
    if len(group['computations']) >= 3:
        raise ValueError('Scale diagnostic group exhausted its three computations')
    group['computations'].append(dict(transaction=identity, action=record['action']))
    state.commit()


def after_action(state, record, result):
    if not record:
        return
    data = store(state)['scopes'][record['scope']]
    action, arguments = record['action'], record['arguments']
    if action == 'resume_specialist' and result.get('status') == 'specialist_resumed':
        decision = arguments['scale_decision']
        if data['groups'] and data['groups'][-1].get('assessment') is None:
            data['groups'][-1]['assessment'] = copy.deepcopy(decision['assessment'])
        data['route'] = dict(route=decision['route'], assessment=copy.deepcopy(decision['assessment']),
            token=(state.latest('scale') or {}).get('artifact_hash'))
    if action == 'review_stage' and result.get('status') in ('accepted', 'rejected'):
        attempt = state.latest('scale')
        prior = attempt.get('scale_review')
        if prior:
            attempt.setdefault('scale_review_history', []).append(copy.deepcopy(prior))
        attempt['scale_review'] = dict(record['review'], verdict=result['status'])
        if record.get('rereview'):
            data['reviewed_tokens'].append(attempt['artifact_hash'])
        data['route'] = None
    group = data.get('active')
    if group and action in ('diagnose', 'render_views', 'reinspect_stage'):
        identity = result.get('id')
        if identity:
            group['diagnostics'].append(identity)
    closes = group and (action in ('escalate', 'review_stage') or len(group['computations']) >= 3)
    if closes:
        if action == 'escalate' and result.get('status') == 'awaiting_global_diagnosis':
            group['assessment'] = copy.deepcopy(arguments['scale_assessment'])
        data['groups'].append(copy.deepcopy(group))
        data['active'] = None
        data['route'] = None
        if result.get('status') != 'accepted':
            state.data['pending'] = dict(kind='escalation', from_stage='scale', source_role='trellis',
                reason='Scale computation group ended: decide overall-scale responsibility, not residual precision',
                local_repair_status='uncertain')
    state.commit()


def rewrite_rules(text, state):
    if not active(state):
        return text
    return text + '\n\n' + INSTRUCTIONS


def enrich(messages, state, role):
    if not enabled(state):
        return messages
    output = copy.deepcopy(messages)
    if active(state) and role in ('trellis', 'global'):
        data = current_store(state)
        payload = dict(policy=binding(), source=source_binding(state),
            current_inspection_token=(state.latest('scale') or {}).get('artifact_hash'),
            computation_groups=len(data['groups']), no_more_diagnosis=stalled(state),
            legacy_evidence_requires_decision=legacy_groups(state),
            current_route=data['route'], current_group=data['active'],
            review_images=list(IMAGES), re_review_available=rereview_allowed(state),
            scope='Overall uniform scale and reliable body correspondence; local-only shape differences transfer downstream')
        if 'rule_delivery_v1' not in state.spec:
            output[0]['content'] = rewrite_rules(output[0]['content'], state)
        output.append(dict(role='user', content=json.dumps(dict(scale_scope=payload), ensure_ascii=False)))
    elif role in ('trellis', 'assembly', 'global'):
        attempt = state.latest('scale') or {}
        record = attempt.get('scale_review') or {}
        if attempt.get('status') == 'accepted' and record.get('verdict') == 'accepted':
            if record.get('token') != attempt.get('artifact_hash') or record.get('source') != source_binding(state):
                raise DeliveryError('Scale handoff evidence source changed')
            output.append(dict(role='user', content=json.dumps(dict(scale_local_handoff=dict(
                scale_attempt=attempt['id'], source=record['source'],
                local_differences=record['report']['local_differences'],
                interpretation='Historical A-only scale observations, not current solid/repair measurements or approval. '
                    'Assess actual current interfaces and images; perform supported necessary repair with existing permissions. '
                    'No automatic geometry success, no changed solid or final visual standards.')), ensure_ascii=False)))
    return output
