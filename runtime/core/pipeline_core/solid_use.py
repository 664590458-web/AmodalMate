import copy
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest, object_hash


POLICY = 'solid_display_ready_v1'
PURPOSES = ('visible_shape_issue', 'visible_opening_issue', 'material_continuity',
    'tool_compatibility', 'evidence_availability')
IMAGES = ('inspection/observed.png', 'inspection/MM.png', 'inspection/mesh_views.jpg')
INSTRUCTIONS = '''SOLID DISPLAY/ASSEMBLY-READINESS REVIEW replaces precision certification ONLY at solid
and its global handoff. Keep the actual solidification operation, independent worker/mesh/closed-solid checks,
file hashes and input isolation. Review current observed A, accepted MM and rendered multi-view geometry:
main shape, visible openings, missing material and abnormal connections must have no known material defect.
When these views and technical receipts are sufficient, review and hand off immediately; no diagnostic is
required solely to certify every wall/window. geometry_review.review_level=display_ready; cite the current
visual_evidence files and genuine applicable evidence. Metric IDs are not used to certify this solid scope.
Do NOT introduce microscopic residual thresholds, floating-point equivalence proofs, exhaustive plane/edge
fits or all-region quantitative audits. These tasks are out of scope, not warnings or future obligations.
Historical precision failures remain historical records; they are not current mandatory defects. Known
blocked/merged openings, missing structure, wrong body or unusable geometry still block. Missing views
require evidence repair, not an invented geometric failure. No automatic acceptance or B/GT access.
Targeted diagnosis requires solid_question naming an allowed purpose, a concrete current concern and its
decision consequence. geometry_review_v1 precision bundles are not advertised at solid; use actual views
or a targeted read-only program. For decision progress, programs may emit material_observations containing
region, status=verified_clear/confirmed_defect/unresolved, evidence, and source_mesh_sha256. New numbers
or reworded uncertainty alone are not progress and cannot justify another diagnosis group or geometry edit.
Re-review of unchanged rejected geometry still requires new current evidence; diagnostics_seen is internal.
solid_audit lists only actual material concerns; an empty regions list is valid when the views suffice.
Keep current recovery/edit limits. Other stages and final interface/pose/collision acceptance are unchanged.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), scope='solid_only')


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Solid display review requires its exact frozen binding')
    from .candidate_review import enabled as geometry_reviews
    if not geometry_reviews(state):
        raise ValueError('Solid display review requires the existing geometry review execution guard')
    return True


def active(state):
    if not enabled(state):
        return False
    pending = state.data.get('pending') or {}
    return (pending.get('stage', pending.get('from_stage')) or state.next_stage()) == 'solid'


def visual_images(state=None):
    from .solid_preparation import enabled as preservation_enabled
    if state is not None and preservation_enabled(state.spec):
        return ('inspection/observed.png', 'inspection/MM.png',
            'outputs/solid_repair_final/comparison_shaded.png',
            'outputs/solid_repair_final/comparison_silhouette.png')
    return IMAGES


def schema(state=None):
    from .candidate_review import GEOMETRY_REVIEW
    result = copy.deepcopy(GEOMETRY_REVIEW)
    result['properties']['categories']['items']['properties']['metric_ids']['maxItems'] = 0
    result['properties'].update(review_level=contracts.field('string', enum=['display_ready']),
        visual_evidence=contracts.field('array', items=contracts.field('string', enum=list(visual_images(state))),
            uniqueItems=True),
        scope_dispositions=contracts.field('array', items=contracts.closed(dict(
            id=contracts.NONEMPTY, disposition=contracts.field('string',
                enum=['resolved_visible', 'out_of_scope_precision', 'still_material']),
            evidence_ids=contracts.field('array', items=contracts.NONEMPTY, minItems=1), reason=contracts.NONEMPTY))))
    result['required'] += ['review_level', 'visual_evidence', 'scope_dispositions']
    return result


def question_schema():
    return contracts.closed(dict(purpose=contracts.field('string', enum=list(PURPOSES)),
        concern=contracts.field('string', minLength=20),
        evidence_ids=contracts.field('array', minItems=1, items=contracts.NONEMPTY),
        decision=contracts.field('string', minLength=20)))


def action_schema(state, role, action, result):
    if not active(state):
        return result
    result = copy.deepcopy(result)
    fields, required = result['properties'], result['required']
    if action == 'review_stage':
        fields['geometry_review'] = schema(state)
        dispositions = fields['geometry_review']['properties']['scope_dispositions']
        identities = sorted(open_defects(state))
        dispositions['description'] = (
            'Use ONLY the exact open defect-ledger IDs listed here, not solid_audit region names or '
            'historical measurement labels. Required IDs for acceptance: ' + str(identities) +
            '. If this list is empty, submit scope_dispositions=[]; describe regional evidence in '
            'solid_audit/categories instead. Do not invent defects to populate this field.')
        if identities:
            dispositions['items']['properties']['id']['enum'] = identities
        else:
            dispositions['maxItems'] = 0
        if 'geometry_review' not in required:
            required.append('geometry_review')
        fields['solid_audit']['properties']['regions']['minItems'] = 0
        fields['solid_audit']['description'] = 'Current visual coverage and actual material issues only; no exhaustive numeric regional audit.'
        fields['review_evidence_ids']['minItems'] = 0
    if action == 'diagnose':
        for key in ('bundle', 'measurements', 'checks'):
            fields.pop(key, None)
        fields['code'] = contracts.NONEMPTY
        if 'code' not in required:
            required.append('code')
    if action == 'diagnose' or action == 'resume_specialist':
        fields['solid_question'] = question_schema()
        if action == 'diagnose':
            required.append('solid_question')
    if action == 'execute_stage' and 'post_edit_diagnosis' in fields:
        fields['post_edit_diagnosis'] = contracts.closed(dict(code=contracts.NONEMPTY,
            solid_question=question_schema()), required=['code', 'solid_question'])
    return result


def validate_question(state, action, arguments):
    if not active(state):
        return None
    needed = action == 'diagnose' or action == 'resume_specialist' and arguments.get('diagnosis_only') is True
    if action == 'resume_specialist' and not needed:
        from technical_diagnostics_v1 import final_review_option
        needed = final_review_option(state)['available']
    value = arguments.get('solid_question')
    if not needed and value is None:
        return None
    contracts.validate(value, question_schema(), 'solid_question')
    from .candidate_review import evidence
    evidence(state, value['evidence_ids'])
    if action == 'diagnose' and arguments.get('bundle'):
        raise ValueError('Solid precision bundles are out of scope; use a targeted question or views')
    return copy.deepcopy(value)


def visual_files(state, attempt, selected):
    from .contracts import contained_file
    from PIL import Image
    images = visual_images(state)
    if set(selected) != set(images):
        raise ValueError('Solid acceptance needs observed A, accepted MM and current multi-view render')
    root = Path(state.directory) / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    for name in images:
        path = contained_file(root, name)
        if digest(path) != attempt.get('files', {}).get(name):
            raise ValueError('Current solid review image missing or changed: ' + name)
        with Image.open(path) as image:
            image.verify()


def open_defects(state):
    import review_efficiency_v1 as efficiency
    return {identity: record for identity, record in efficiency.ledger(state).items()
        if not record.get('closed_at') and record.get('definition_role', 'trellis') != 'assembly'}


def validate_geometry(state, report, accepting):
    from . import candidate_review
    contracts.validate(report, schema(state), 'geometry_review')
    base = {key: report[key] for key in candidate_review.GEOMETRY_REVIEW['properties']}
    candidate_review._validate_geometry_legacy(state, base, False)
    attempt = state.latest('solid')
    if any(category['metric_ids'] for category in report['categories']):
        raise ValueError('Precision residual metric gates do not belong to solid display review')
    dispositions = {row['id']: row for row in report['scope_dispositions']}
    if len(dispositions) != len(report['scope_dispositions']):
        raise ValueError('Each prior defect needs a single stable scope disposition')
    defects = open_defects(state)
    if set(dispositions) - set(defects) or accepting and set(dispositions) != set(defects):
        raise ValueError('scope_dispositions must use exact open defect-ledger IDs, not solid_audit region names: '
            'required=' + str(sorted(defects)) + '; received=' + str(sorted(dispositions)) +
            '. Use [] when required is empty; retain regional observations in solid_audit/categories.')
    for identity, disposition in dispositions.items():
        candidate_review.evidence(state, disposition['evidence_ids'])
        if disposition['disposition'] == 'out_of_scope_precision' and defects[identity]['definition']['kind'] not in (
                'surface_roughness', 'plane_deviation'):
            raise ValueError('Known material/tool defects cannot be reclassified as precision-only')
        if accepting and disposition['disposition'] == 'still_material':
            raise ValueError('Unresolved material defect cannot pass')
    if not accepting:
        return
    categories = {row['category']: row for row in report['categories']}
    if (not attempt or attempt.get('receipt', {}).get('hard_pass') is not True
            or report['unresolved_critical'] or report['preservation'] != 'preserved'
            or any(row['status'] in ('fail', 'unresolved') for row in categories.values())
            or any(categories[name]['status'] != 'pass' for name in ('main_shape', 'preservation'))):
        raise ValueError('Solid technical failure, visible material defect or missing evidence cannot pass')
    visual_files(state, attempt, report['visual_evidence'])


def validate_review(state, role, identities, audit, accepting):
    import workflow_diagnostics_v1 as legacy
    from .candidate_review import evidence
    if role != 'trellis':
        raise PermissionError('Only TRELLIS reviews solid geometry')
    identities = identities or []
    allowed = set(legacy.reusable_trials(state, role))
    if len(identities) > 8 or len(identities) != len(set(identities)) or not set(identities) <= allowed:
        raise ValueError('Solid review evidence must be current completed own-role diagnostics')
    if state.latest('solid')['status'] == 'rejected':
        option = legacy.rereview_option(state, role)
        if not option['available'] or not set(identities).intersection(option['evidence_ids']):
            raise ValueError('Same-mesh re-review still requires new current evidence after the prior review')
    if audit is not None:
        from .actions import SOLID_AUDIT
        contract = copy.deepcopy(SOLID_AUDIT)
        contract['properties']['regions']['minItems'] = 0
        contracts.validate(audit, contract, 'solid_audit')
        if not audit['coverage'].strip() or not audit['global_integrity'].strip():
            raise ValueError('Describe actual current views and material coverage')
        for region in audit['regions']:
            evidence(state, region['evidence_ids'])
            if accepting and region['status'] in ('confirmed_defect', 'uncertain'):
                raise ValueError('Unresolved material issue cannot accompany solid acceptance')
    from preparation_backend_v1 import Backend
    for identity in identities:
        Backend(state).diagnostic_trial(role, identity, require_current=True)


def validate_rework(state, stage, operation, plan):
    if stage != 'solid' or operation not in ('novel', 'known') or not state.latest('solid'):
        return
    attempt = state.latest('solid')
    regions = (attempt.get('review', {}).get('solid_audit') or {}).get('regions', [])
    if not any(region['status'] == 'confirmed_defect' and set(region['evidence_ids']).intersection(
            (plan or {}).get('evidence_ids', [])) for region in regions):
        raise ValueError('Solid edit needs a located confirmed material defect, not missing precision proof')


def record_review(state, report, attempt, verdict):
    attempt['geometry_review'].update(review_level='display_ready', geometry_final_pass=verdict == 'accepted',
        acceptance_policy=binding(), scope_dispositions=copy.deepcopy(report['scope_dispositions']),
        report_sha256=object_hash(report), evidence_bindings=review_bindings(state, report),
        defect_bindings={identity: object_hash(row['definition']) for identity, row in open_defects(state).items()})


def review_bindings(state, report):
    identities = {identity for row in report['categories'] + report['scope_dispositions'] for identity in row['evidence_ids']}
    result = {}
    for identity in sorted(identities):
        attempt = next((row for row in state.data['attempts'] if row['id'] == identity), None)
        if attempt:
            result[identity] = dict(kind='artifact', artifact_hash=attempt.get('artifact_hash'))
            continue
        diagnostic = next((row for row in state.data['diagnostics'] if row['id'] == identity), None)
        if not diagnostic:
            raise ValueError('Missing validated solid evidence: ' + identity)
        from .evidence_handoff import source_identity
        result[identity] = dict(kind='diagnostic', source=source_identity(diagnostic))
    return result


def assert_handoff(state):
    import review_efficiency_v1 as efficiency
    if any(row.get('definition_role') == 'assembly' and not row.get('closed_at')
            and (row.get('deferred') or row.get('requires_final_recheck')) for row in efficiency.ledger(state).values()):
        raise ValueError('Unresolved assembly defects retain their original final acceptance requirements')
    attempt = state.latest('solid')
    record = (attempt or {}).get('geometry_review', {})
    if (not attempt or attempt.get('status') != 'accepted' or attempt.get('receipt', {}).get('hard_pass') is not True
            or record.get('acceptance_policy') != binding() or record.get('verdict') != 'accepted'
            or record.get('artifact_hash') != attempt.get('artifact_hash')):
        raise ValueError('Solid handoff needs the current policy-bound accepted visual/material review')
    report = record['report']
    if record.get('report_sha256') != object_hash(report) or record.get('evidence_bindings') != review_bindings(state, report):
        raise ValueError('Solid review report or its validated source bindings changed')
    if any(record.get('defect_bindings', {}).get(identity) != object_hash(row['definition'])
            for identity, row in open_defects(state).items()):
        raise ValueError('New or changed material evidence requires an explicit current solid review')
    if not state.latest('mm') or state.latest('mm')['id'] != report['reference_mm'] or state.latest('mm')['status'] != 'accepted':
        raise ValueError('Solid review MM reference is no longer current')
    from .contracts import verify_artifacts
    for identity, source in record['evidence_bindings'].items():
        if source['kind'] == 'diagnostic':
            verify_artifacts(Path(state.directory) / 'diagnostics' / identity / 'sandbox', source['source']['files'])
        else:
            original = next(row for row in state.data['attempts'] if row['id'] == identity)
            if state.data['current'].get(original['stage']) != identity or original.get('status') in ('invalidated', 'running'):
                raise ValueError('Validated solid evidence artifact is no longer current')
    visual_files(state, attempt, report['visual_evidence'])


def review_packet(state, packet):
    if not active(state):
        return packet
    packet = copy.deepcopy(packet)
    packet['review_readiness'] = dict(policy=POLICY, automatic_acceptance=False,
        required='Current visual/material review plus unchanged independent technical admission')
    packet['scope_disposition_requirements'] = dict(required_ids=sorted(open_defects(state)),
        source='open defect ledger, NOT solid_audit.regions or historical measurement labels',
        empty_ledger_value=[], regional_evidence_location='solid_audit/categories')
    packet['pending_rechecks'] = []
    packet['fixed_diagnostics'] = dict(targeted_question_required=True, purposes=list(PURPOSES),
        precision_certification='outside_solid_scope_not_a_warning_or_task')
    packet['defects'] = {identity: dict(id=identity, kind=row.get('definition', {}).get('kind'),
        definition=row.get('definition'), definition_role=row.get('definition_role'),
        historical_record=True, scope_disposition_required=not bool(row.get('closed_at')))
        for identity, row in packet['defects'].items()}
    return packet


def decision_signatures(state):
    from .diagnostic_evidence import metric_findings
    attempt = state.latest('solid')
    if not attempt:
        return []
    source = attempt.get('files', {}).get('outputs/solid_repair_final/raw.npz')
    if not source:
        return []
    result = set()
    for record in state.data.get('diagnostics', []):
        if record.get('status') != 'completed' or record.get('stage') != 'solid':
            continue
        findings = metric_findings(state, record)
        for row in findings.get('material_observations', []):
            if (isinstance(row, dict) and row.get('source_mesh_sha256') == source and row.get('region')
                    and row.get('status') in ('confirmed_defect', 'verified_clear') and row.get('evidence')):
                result.add(object_hash([source, row['region'], row['status']]))
    return sorted(result)


def enrich(messages, state):
    if not active(state):
        return messages
    output = copy.deepcopy(messages)
    if 'rule_delivery_v1' not in state.spec:
        output[0]['content'] = rewrite_rules(output[0]['content'], state)
    output[0]['content'] += '\n' + INSTRUCTIONS
    return output


def rewrite_rules(text, state):
    if not active(state):
        return text
    substitutions = {
        'At review_stage for trellis/solid/repair provide geometry_review':
            'At review_stage for trellis/repair provide geometry_review',
        'Global solid/final approval must verify these recorded reviews remain bound to current artifacts.':
            'Global approval verifies current artifact bindings; solid uses its explicit display-readiness policy.',
        'After repeated solid rejections, solid_audit must cover the principal openings and supported walls in a common frame, not only\nthe last little cutter.':
            'At solid, audit actual visible material concerns with current views; no exhaustive quantitative opening/wall checklist.',
        'If coverage is missing, diagnose/re-review rather than cut.':
            'If material evidence needed for this decision is missing, obtain the specific view or check rather than cut.',
    }
    for before, after in substitutions.items():
        text = text.replace(before, after)
    import review_efficiency_v1 as efficiency
    if efficiency.INSTRUCTIONS in text:
        before = efficiency.INSTRUCTIONS
        start = before.index('raw_admission is NOT final geometric acceptance.')
        end = before.index('Keep stable defect IDs across attempts.')
        replacement = (before[:start] + 'At solid use display_ready review and explicit scope_dispositions for prior defects. '
            'Material defects still need current visual evidence. Out-of-scope surface precision is not a warning or task. '
            'Other stages retain their existing numeric review contracts.\n' + before[end:])
        replacement = replacement.replace('Use diagnose bundle=geometry_review_v1 with measurements',
            'Outside solid, use diagnose bundle=geometry_review_v1 with measurements')
        text = text.replace(before, replacement)
    return text
