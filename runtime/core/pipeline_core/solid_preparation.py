import copy
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest, object_hash, read


POLICY = 'shape_preserving_solid_v1'
SOURCE = 'outputs/official_geometry_standard/G4/raw.npz'
OUTPUT = 'outputs/solid_repair_final/raw.npz'
COMPARISON = 'outputs/solid_repair_final/comparison.json'
CHECKS = ('shape', 'surface', 'openings', 'connections', 'preservation')
INSTRUCTIONS = '''SHAPE-PRESERVING SOLID PREPARATION: solid remains mandatory and subsequent Boolean
repair still requires a usable closed solid. Do not confuse solid preparation with mandatory voxelization.
Use execute_stage solid/default parameters.solid_preparation: route=preserve for an already valid solid;
route=local for explicitly selected duplicate triangles, seam vertex welds or boundary stitching;
route=voxel only when local repair is unsuitable, with a concrete local_unsuitable_reason and evidence.
The executor first checks whether the retained cleanup is already Boolean-usable and preserves it byte-for-byte
when it is. All new proposals start from the current accepted cleanup, never a degraded previous solid.
Local repairs use source IDs and an explicit region. Preserve normal exterior faces; do not automatically cap
intentional openings or impose hidden hole patterns. Added triangles must be individually proposed using
existing boundary vertices. A single-axis hole/cylinder assumption is not permission for global smoothing.
Local inapplicability returns a choice to global; it NEVER silently starts voxelization. The original recovery
counts still apply. Different words or repeated identical edits are not new progress.
Before reviewing solid, inspect the bound BEFORE cleanup / AFTER solid shaded and silhouette comparison.
Provide solid_comparison with actual visible findings. Newly visible grooves, fragments, closure of openings,
missing body or abnormal bridges cannot pass merely because is_volume or Boolean checks passed.
Missing or changed comparison evidence is a delivery fault, not a reason to regenerate the object.
If conversion degraded the shape, global may choose a different local proposal or source-based solid redo
without rerunning accepted MM/TRELLIS. No compulsory repair of the damaged conversion and no forced
local attempt merely to unlock fallback. No precision residual certification, automatic acceptance or B/GT access.'''


def binding():
    directory = Path(__file__).parent
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        worker_sha256=digest(directory / 'solid_preparation_worker.py'),
        geometry_sha256=digest(directory / 'solid_local_mesh.py'))


def enabled(spec):
    value = spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Solid preservation requires its exact frozen binding')
    from . import solid_use, evidence_handoff, recovery_choice
    if (spec.get('workflow_convergence_v1', {}).get('geometry_candidate_checks') != 'geometry_candidate_v1'
            or not spec.get('stability_runtime_v1')
            or any(spec.get(module.POLICY) != module.binding()
                for module in (solid_use, evidence_handoff, recovery_choice))):
        raise ValueError('Solid preservation requires bound visual review, handoff, recovery and managed stability workers')
    return True


def active(state):
    pending = state.data.get('pending') or {}
    return enabled(state.spec) and (pending.get('stage') or pending.get('from_stage') or state.next_stage()) == 'solid'


def assert_handoff(state):
    attempt = state.latest('solid')
    comparison(state, attempt)
    report = attempt.get('solid_comparison_review') or {}
    if (attempt['status'] != 'accepted' or report.get('verdict') != 'accepted'
            or report.get('artifact_hash') != attempt['artifact_hash'] or report.get('policy') != binding()):
        raise ValueError('Current accepted before/after solid visual review required for handoff')
    validate_review(state, report['report'], True)


def plan_schema():
    number = contracts.field('number')
    coordinate = contracts.field('array', items=number, minItems=3, maxItems=3)
    index = contracts.field('integer', minimum=0)
    return contracts.closed(dict(route=contracts.field('string', enum=['preserve', 'local', 'voxel']),
        source_sha256=contracts.NONEMPTY, evidence_ids=contracts.field('array', items=contracts.NONEMPTY, minItems=1),
        reason=contracts.NONEMPTY, protected_openings=contracts.NONEMPTY,
        local_unsuitable_reason=contracts.field('string'),
        region=contracts.field('array', items=coordinate, minItems=2, maxItems=2),
        welds=contracts.field('array', items=contracts.field('array', items=index, minItems=2, maxItems=2)),
        remove_duplicate_faces=contracts.field('array', items=index, uniqueItems=True),
        add_boundary_faces=contracts.field('array', items=contracts.field('array', items=index, minItems=3, maxItems=3))),
        required=['route', 'source_sha256', 'evidence_ids', 'reason', 'protected_openings'])


def review_schema():
    return contracts.closed(dict(comparison_sha256=contracts.NONEMPTY,
        checks=contracts.field('array', minItems=len(CHECKS), maxItems=len(CHECKS),
            items=contracts.closed(dict(check=contracts.field('string', enum=list(CHECKS)),
                status=contracts.field('string', enum=['pass', 'fail', 'unresolved', 'not_applicable']),
                location=contracts.NONEMPTY, evidence=contracts.NONEMPTY)))))


def action_schema(state, role, action, result):
    if not active(state):
        return result
    result = copy.deepcopy(result)
    if action == 'execute_stage':
        result['properties']['operation'] = contracts.field('string', enum=['default', 'reinspect'])
        result['properties']['parameters'] = contracts.closed(dict(solid_preparation=plan_schema()), required=[])
        result['properties']['code'] = contracts.field('null')
    if action == 'review_stage':
        result['properties']['solid_comparison'] = review_schema()
        result['required'].append('solid_comparison')
    return result


def request(state, role, stage, operation, parameters, code, method):
    if stage != 'solid' or not enabled(state.spec):
        return parameters, None
    if operation == 'reinspect':
        return parameters, None
    if role != 'trellis' or operation != 'default' or code or method:
        raise PermissionError('Bound solid preparation uses explicit source-based routes, not legacy authored/known executors')
    if set(parameters or {}) != {'solid_preparation'}:
        raise ValueError('Select preserve, a bounded local repair, or explicitly justified voxel fallback')
    proposal = copy.deepcopy(parameters['solid_preparation'])
    contracts.validate(proposal, plan_schema(), 'solid_preparation')
    source = state.latest('cleanup')
    if not source or source['status'] != 'accepted' or not source.get('files', {}).get(SOURCE):
        raise ValueError('Current accepted cleanup is required')
    if proposal['source_sha256'] != source['files'][SOURCE]:
        raise ValueError('Solid source hash changed; do not reuse old mesh IDs')
    from .candidate_review import evidence
    from .recovery_dispatch import preparation_evidence
    if not preparation_evidence(state, proposal):
        evidence(state, proposal['evidence_ids'])
    if source['id'] not in proposal['evidence_ids']:
        raise ValueError('The retained cleanup must be explicitly referenced')
    edits = ('region', 'welds', 'remove_duplicate_faces', 'add_boundary_faces')
    if proposal['route'] == 'local':
        if 'region' not in proposal or not any(proposal.get(name) for name in edits[1:]):
            raise ValueError('Local preparation needs an explicit region and actual selected edits')
    elif any(name in proposal for name in edits):
        raise ValueError('Non-local routes cannot smuggle local edits')
    if proposal['route'] == 'voxel' and not proposal.get('local_unsuitable_reason', '').strip():
        raise ValueError('Voxel fallback needs a concrete local-inapplicability reason, not a compulsory failed repair')
    proposal.update(source_attempt=source['id'], source_artifact=source['artifact_hash'], policy=binding())
    return {}, proposal


def comparison(state, attempt):
    from .contracts import contained_file
    from .diagnostic_delivery import DeliveryError
    from PIL import Image
    try:
        root = Path('attempts') / attempt['id'] / 'workspace/cases' / state.spec['case_id']
        path = contained_file(state.directory, root / COMPARISON)
        if digest(path) != attempt['files'].get(COMPARISON):
            raise ValueError('Solid comparison record changed')
        record = read(path)
        source = state.latest('cleanup')
        if (not source or source['id'] != attempt['dependencies'].get('cleanup')
                or source['status'] != 'accepted' or record['policy'] != binding()
                or record['source_attempt'] != source['id']
                or record['source_artifact'] != source['artifact_hash']
                or record['source_sha256'] != source['files'][SOURCE]
                or record['source_sha256'] != attempt['files'].get(SOURCE)
                or record['result_sha256'] != attempt['files'].get(OUTPUT)):
            raise ValueError('Solid comparison has stale source/result bindings')
        for relative in (SOURCE, OUTPUT):
            if digest(contained_file(state.directory, root / relative)) != attempt['files'][relative]:
                raise ValueError('Comparison mesh changed')
        images = []
        if set(record['images']) != {'outputs/solid_repair_final/comparison_shaded.png',
                'outputs/solid_repair_final/comparison_silhouette.png'}:
            raise ValueError('Both solid comparison sheets are required')
        for relative, checksum in record['images'].items():
            image = contained_file(state.directory, root / relative)
            if digest(image) != checksum or attempt['files'].get(relative) != checksum:
                raise ValueError('Comparison image missing or changed')
            with Image.open(image) as loaded:
                loaded.verify()
            images.append(image)
        return record, images
    except (KeyError, ValueError, OSError, TypeError) as error:
        raise DeliveryError('Solid comparison unavailable; repair evidence, not geometry: ' + str(error)) from error


def validate_review(state, report, accepting):
    contracts.validate(report, review_schema(), 'solid_comparison')
    attempt = state.latest('solid')
    comparison(state, attempt)
    if report['comparison_sha256'] != attempt['files'][COMPARISON]:
        raise ValueError('Review must bind the supplied before/after comparison')
    rows = {row['check']: row for row in report['checks']}
    if set(rows) != set(CHECKS):
        raise ValueError('Each solid preservation check must appear once')
    if accepting and (not attempt['receipt'].get('hard_pass')
            or any(row['status'] in ('fail', 'unresolved') for row in rows.values())
            or any(rows[name]['status'] != 'pass' for name in ('shape', 'surface', 'preservation'))):
        raise ValueError('Visible conversion damage or missing evidence cannot pass on Boolean validity alone')


def record_review(state, attempt, report, result):
    attempt['solid_comparison_review'] = dict(report=copy.deepcopy(report), policy=binding(),
        artifact_hash=attempt['artifact_hash'], verdict=result['status'])
    if result['status'] == 'rejected' and any(row['status'] == 'fail' for row in report['checks']):
        state.data['pending'] = dict(kind='escalation', source_role='trellis', from_stage='solid',
            target_stage='solid', evidence_ids=[attempt['id']], reason='Visible solid conversion damage: '
                'global chooses source-based local repair or justified fallback; retain accepted cleanup/MM/TRELLIS.',
            solid_comparison=copy.deepcopy(report))
    state.commit()


def unfinished(state, attempt):
    if not enabled(state.spec) or attempt['stage'] != 'solid':
        return None
    evidence = attempt.get('receipt', {}).get('evidence', {}).get('solid_preparation')
    if not evidence or evidence['status'] != 'needs_choice':
        return None
    attempt['status'] = 'rejected'
    attempt['preparation_incomplete'] = evidence
    state.data['pending'] = dict(kind='escalation', source_role='trellis', from_stage='solid', target_stage='solid',
        evidence_ids=[attempt['id']], reason=evidence['reason'], preparation_incomplete=True,
        source_attempt=evidence['source_attempt'], no_geometry_acceptance=True)
    from . import recovery
    if recovery.enabled(state) and evidence.get('effective_route') == 'local':
        issue = recovery.ensure_issue(state)
        if attempt['id'] not in {row['attempt'] for row in issue['local_reviews']}:
            store = recovery.data(state)
            issue['local_reviews'].append(dict(attempt=attempt['id'], artifact_hash=attempt['artifact_hash'],
                improved=False, no_geometry_acceptance=True,
                method_fingerprint=store.get('attempt_methods', {}).get(attempt['id'])))
            issue['consecutive_no_improvement'] += 1
            issue['extra_active'] = False
    state.commit()
    return dict(status='awaiting_global_diagnosis', attempt=attempt['id'], hard_pass=False,
        preparation_incomplete=True, reason=evidence['reason'], automatic_fallback=False, next_action='global')


def enrich(messages, state, role):
    if not active(state) or role not in ('trellis', 'global'):
        return messages
    import diagnostic_delivery_v1 as media
    output = copy.deepcopy(messages)
    output[0]['content'] += '\n\n' + INSTRUCTIONS
    source = state.latest('cleanup')
    content = [dict(type='input_text', text=media.json.dumps(dict(solid_preparation_policy=binding(),
        source_attempt=source['id'] if source else None,
        source_sha256=source.get('files', {}).get(SOURCE) if source else None,
        available_local_operations=['selected duplicate removal', 'explicit vertex weld', 'explicit boundary triangles'],
        no_automatic_geometry_acceptance=True)))]
    attempt = state.latest('solid')
    if attempt and attempt.get('files', {}).get(OUTPUT) and not attempt.get('preparation_incomplete'):
        record, images = comparison(state, attempt)
        content.append(dict(type='input_text', text=media.json.dumps(dict(solid_comparison=record,
            comparison_sha256=attempt['files'][COMPARISON],
            labels='Top BEFORE accepted cleanup; bottom AFTER solid. Identical cameras, scale and shading.',
            recovery_evidence=[dict(identity=attempt['id'], path=str(image.relative_to(
                state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id'])),
                sha256=digest(image)) for image in images]))))
        root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
        superseded = {media.image_message(root / relative)['image_url']
            for relative in ('inspection/mesh_views.jpg', 'inspection/before/mesh_views.jpg')
            if (root / relative).is_file()}
        for message in output:
            if isinstance(message.get('content'), list):
                message['content'] = [part for part in message['content']
                    if part.get('type') != 'input_image' or part.get('image_url') not in superseded]
        existing = {part.get('image_url') for message in output if isinstance(message.get('content'), list)
            for part in message['content'] if part.get('type') == 'input_image'}
        for image in images:
            part = media.image_message(image)
            if part['image_url'] not in existing:
                content.append(part)
                existing.add(part['image_url'])
    output.append(dict(role='user', content=content))
    return output
