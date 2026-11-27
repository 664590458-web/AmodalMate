import copy
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest


POLICY = 'trellis_display_ready_v1'
IMAGES = ('inspection/observed.png', 'inspection/MM.png', 'inspection/mesh_views.jpg')
MESH = 'outputs/G4/raw.npz'
EDIT_OPERATIONS = ('novel', 'known', 'geometry_prior', 'approved')
INSTRUCTIONS = '''TRELLIS VISUAL ADMISSION replaces numerical regularity certification ONLY for raw
TRELLIS review. Keep generation and evidence-supported geometric-prior mesh correction, including novel
geometry tools; this is separate from later B-guided interface repair. Do not regenerate or edit merely
because a precision measurement is missing. Compare observed A, accepted MM and current multi-view mesh:
the main shape and principal structures should be plausible, with no known obvious missing body, severe
deformation, blocked opening or harmful connection. MM hidden detail is uncertain, not exact ground truth.
Ordinary roughness, small irregularities and missing circle/plane/spacing/symmetry measurements are NOT
defects, warnings, mandatory diagnostics or deferred repair obligations. Retained historical certification
gaps do not become current geometric defects; do not rewrite historical reviews. No exhaustive wall/section coverage
or quantitative remote-preservation proof is required. In the existing five geometry_review categories,
pass means visually adequate for the next stage, NOT numerically certified; use not_applicable with a
specific reason for unsupported regularity. Missing precision alone is not unresolved_critical.
Use review_level=visual_admission, empty metric_ids, and the supplied current visual_evidence. After a mesh
edit, comparison_attempt names the supplied source attempt: inspect its attached before view and the current
after view, explain the visible effect and overall preservation in the existing category evidence. Check the
changed area for obvious blockage, penetration or body damage; do not automatically audit every other hole.
If useful, numerical tools may investigate a concrete visible concern or an essential obscured structure.
Do not run the blanket geometry_review_v1 certification bundle. Views sufficient for a decision require no
diagnostic. Actual visible defects or insufficient essential visual evidence still prevent acceptance;
unseen critical structure is not automatically clear. Counts and bounding boxes alone do not prove preservation.
Do not approve a known serious defect merely because later repair might fix it. File/hash validity and original
technical gates remain mandatory. Rejection can report actual failure or missing evidence without invented
measurements. Global coordination uses this same scope, not a request for blanket numerical certification.
B/GT isolation, model, permissions, edit/recovery limits, later-stage review and final assembly are unchanged.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), scope='trellis_only')


def bind_spec(spec):
    result = copy.deepcopy(spec)
    result[POLICY] = binding()
    return result


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('TRELLIS visual admission requires its exact frozen binding')
    from .candidate_review import enabled as geometry_reviews
    if not geometry_reviews(state):
        raise ValueError('TRELLIS visual admission requires the existing geometry review guard')
    if state.spec.get('workflow_convergence_v1', {}).get('review_efficiency'):
        raise ValueError('Legacy deferred numerical-defect review requires an explicit migration before visual admission')
    return True


def active(state):
    if not enabled(state):
        return False
    consultation = state.data.get('consultation')
    if consultation:
        return consultation.get('stage') == 'trellis'
    pending = state.data.get('pending') or {}
    return (pending.get('stage', pending.get('from_stage')) or state.next_stage()) == 'trellis'


def schema():
    from .candidate_review import GEOMETRY_REVIEW
    result = copy.deepcopy(GEOMETRY_REVIEW)
    result['properties']['categories']['items']['properties']['metric_ids']['maxItems'] = 0
    result['properties'].update(
        review_level=contracts.field('string', enum=['visual_admission']),
        visual_evidence=contracts.field('array', items=contracts.field('string', enum=list(IMAGES)), uniqueItems=True),
        comparison_attempt=contracts.field('string', description='Supplied before-view attempt ID for a mesh edit; otherwise empty.'))
    result['required'] += ['review_level', 'visual_evidence', 'comparison_attempt']
    return result


def action_schema(state, role, action, result):
    if role not in ('trellis', 'global') or not active(state):
        return result
    result = copy.deepcopy(result)
    if action == 'review_stage' and role == 'trellis':
        result['properties']['geometry_review'] = schema()
    if action == 'diagnose':
        for name in ('bundle', 'measurements'):
            result['properties'].pop(name, None)
            if name in result['required']:
                result['required'].remove(name)
    return result


def guard(state, action, arguments):
    if active(state) and action == 'diagnose' and arguments.get('bundle') == 'geometry_review_v1':
        raise ValueError('TRELLIS admission uses views or targeted diagnosis, not blanket numerical certification')


def comparison_source(state, attempt):
    if not attempt or attempt.get('operation') not in EDIT_OPERATIONS:
        return None
    prior = []
    for row in state.data.get('attempts', []):
        if row['id'] == attempt['id']:
            break
        if row.get('stage') == 'trellis' and row.get('artifact_hash') and (
                row.get('files', {}).get(MESH) or row.get('receipt', {}).get('hard_pass') is True):
            prior.append(row)
    referenced = (attempt.get('plan') or {}).get('evidence_ids', [])
    selected = [row for row in prior if row['id'] in referenced]
    if len(selected) > 1:
        raise ValueError('Ambiguous TRELLIS edit source; preserve evidence instead of guessing a before view')
    source = selected[0] if selected else prior[-1] if prior else None
    if source and source.get('status') == 'technical_blocked' and IMAGES[-1] not in source.get('files', {}):
        checksum = source.get('files', {}).get(MESH)
        verified_file(state, source, MESH)
        candidates = [row for row in prior if row is not source and row.get('files', {}).get(MESH) == checksum
            and row.get('files', {}).get(IMAGES[-1])]
        if candidates:
            source = candidates[-1]
            verified_file(state, source, MESH)
            verified_file(state, source, IMAGES[-1], image=True)
    return source


def verified_file(state, attempt, name, image=False):
    from .contracts import contained_file
    root = contained_file(state.directory, 'attempts/' + attempt['id'] + '/workspace/cases/' + state.spec['case_id'])
    path = contained_file(root, name)
    if not attempt.get('files', {}).get(name) or digest(path) != attempt['files'][name]:
        raise ValueError('TRELLIS review evidence missing or changed: ' + attempt['id'] + '/' + name)
    if image:
        from PIL import Image
        with Image.open(path) as pixels:
            pixels.verify()
    return path


def validate_geometry(state, report, accepting):
    from . import candidate_review
    contracts.validate(report, schema(), 'geometry_review')
    base = {key: report[key] for key in candidate_review.GEOMETRY_REVIEW['properties']}
    candidate_review._validate_geometry_legacy(state, base, False)
    if not accepting:
        return
    attempt = state.latest('trellis')
    categories = {row['category']: row for row in report['categories']}
    if (not attempt or attempt.get('receipt', {}).get('hard_pass') is not True
            or report['unresolved_critical'] or report['preservation'] != 'preserved'
            or any(row['status'] in ('fail', 'unresolved') for row in categories.values())
            or any(categories[name]['status'] != 'pass' for name in ('main_shape', 'preservation'))):
        raise ValueError('TRELLIS technical failure, visible defect or missing essential evidence cannot pass')
    if set(report['visual_evidence']) != set(IMAGES):
        raise ValueError('TRELLIS admission requires observed A, accepted MM and current multi-view geometry')
    if any(attempt['id'] not in categories[name]['evidence_ids'] for name in ('main_shape', 'preservation')):
        raise ValueError('Visual admission must cite the current TRELLIS artifact, not only historical evidence')
    verified_file(state, attempt, MESH)
    for name in IMAGES:
        verified_file(state, attempt, name, image=True)
    source = comparison_source(state, attempt)
    if report['comparison_attempt'] != (source['id'] if source else ''):
        raise ValueError('Before/after comparison must name the supplied TRELLIS source attempt')
    if source:
        verified_file(state, source, MESH)
        verified_file(state, source, IMAGES[-1], image=True)


def record_review(state, report, attempt):
    source = comparison_source(state, attempt) if attempt['geometry_review']['verdict'] == 'accepted' else None
    attempt['geometry_review'].update(review_policy=POLICY, binding=binding(),
        visual_bindings={name: attempt.get('files', {}).get(name) for name in report['visual_evidence']},
        mesh_sha256=attempt.get('files', {}).get(MESH),
        comparison_source=None if source is None else dict(id=source['id'], artifact_hash=source['artifact_hash'],
            mesh_sha256=source['files'][MESH], image_sha256=source['files'].get(IMAGES[-1])),
        numerical_certification='not_required', automatic_acceptance=False)


def rewrite_rules(text, state):
    if not active(state):
        return text
    start = 'At review_stage for trellis/solid/repair provide geometry_review'
    end = 'No new manufacturing precision.'
    while start in text:
        before, remainder = text.split(start, 1)
        if end not in remainder:
            raise ValueError('Cannot safely scope TRELLIS numerical review instructions')
        text = before + 'At TRELLIS review use the bound visual-admission contract below. Other stages retain their own contracts.\n' + remainder.split(end, 1)[1]
    text = text.replace('Geometry regularization and evidence-ranked interface selection are mandatory for this version.',
        'Evidence-supported geometry correction remains available; numerical regularity certification is not required at TRELLIS.')
    text = text.replace('Geometry regularization and evidence-ranked connection selection are mandatory for this version.',
        'Evidence-supported geometry correction remains available; numerical regularity certification is not required at TRELLIS.')
    text = text.replace('A supported crooked\nhole group or distorted principal contour is NOT an exempt local detail. Reject then use novel mesh repair;',
        'Obvious supported structural deformation still requires correction. For a concrete visible defect use novel mesh repair;')
    if INSTRUCTIONS not in text:
        text += '\n' + INSTRUCTIONS
    return text


def enrich(messages, state, role):
    if role not in ('trellis', 'global') or not active(state):
        return messages
    output = copy.deepcopy(messages)
    if 'rule_delivery_v1' not in state.spec:
        output[0]['content'] = rewrite_rules(output[0]['content'], state)
    attempt = state.latest('trellis')
    source = comparison_source(state, attempt)
    if source:
        import diagnostic_delivery_v1 as delivery
        try:
            path = verified_file(state, source, IMAGES[-1], image=True)
        except (OSError, ValueError) as error:
            output.append(dict(role='user', content='TRELLIS comparison evidence unavailable; repair evidence delivery, not geometry: ' + str(error)))
        else:
            image = delivery.image_message(path)
            existing = {part.get('image_url') for message in output if isinstance(message.get('content'), list)
                for part in message['content'] if part.get('type') == 'input_image'}
            content = [dict(type='input_text', text=
                'Historical BEFORE view, not current geometry: comparison_attempt=' + source['id']
                + '; artifact_hash=' + source['artifact_hash'] + '; image_sha256=' + source['files'][IMAGES[-1]]
                + '. Compare with current AFTER views for local edit effects and overall preservation; no full numerical audit.')]
            if image.get('image_url') not in existing:
                content.append(image)
            output.append(dict(role='user', content=content))
    return output
