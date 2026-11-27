import copy
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest, object_hash

POLICY = 'cleanup_visual_review_v1'
CHECKS = ('body', 'surface', 'openings', 'connections', 'preservation')
MESH = 'outputs/official_geometry_standard/G4/raw.npz'
SOURCE = 'outputs/G4/raw.npz'
VIEWS = ['front', 'side', 'oblique']
INSTRUCTIONS = '''CLEANUP VISUAL REVIEW: compare the automatically supplied shared-camera BEFORE
(accepted TRELLIS) and AFTER (current cleanup) shaded and silhouette sheets. Judge body/contour retention,
new holes or fragmentation, visible opening blockage, abnormal connections or lost parts, and preservation.
Visible new surface damage must be rejected even if sampled distances and silhouette overlap are good.
Never defer visible cleanup damage to solid processing. Small invisible errors require no precision proof.
Cleanup need not already be watertight or a solid. Technical validity alone is not visual acceptance.
Submit cleanup_review with the supplied comparison binding and all five checks, naming the visible location
and evidence. Missing/unclear essential views are unresolved, not passes or invented geometry defects.
Use extra views or a targeted measurement only for a concrete unanswered concern, not blanket certification.
A rejection with visible damage forwards these actual images to global without another consultation.
Global chooses supported local correction or redo from the retained source; no compulsory patch trial.
Do not repeat an unchanged failed cleanup operation or regenerate accepted MM/TRELLIS for cleanup damage.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), scope='cleanup_only')


def enabled(state):
    value = state.spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Cleanup visual review requires its exact frozen binding')
    from . import candidate_review, evidence_handoff
    if not candidate_review.enabled(state) or not evidence_handoff.enabled(state):
        raise ValueError('Cleanup visual review requires geometry review and authorized evidence handoff')
    return True


def active(state):
    if not enabled(state):
        return False
    if state.data.get('consultation'):
        return state.data['consultation'].get('stage') == 'cleanup'
    pending = state.data.get('pending') or {}
    return (pending.get('stage', pending.get('from_stage')) or state.next_stage()) == 'cleanup'


def schema():
    return contracts.closed(dict(comparison=contracts.NONEMPTY, source_attempt=contracts.NONEMPTY,
        checks=contracts.field('array', minItems=len(CHECKS), maxItems=len(CHECKS), items=contracts.closed(dict(
            check=contracts.field('string', enum=list(CHECKS)),
            status=contracts.field('string', enum=['pass', 'fail', 'unresolved', 'not_applicable']),
            location=contracts.NONEMPTY, evidence=contracts.NONEMPTY)))))


def action_schema(state, role, action, result):
    if active(state) and action == 'review_stage':
        result = copy.deepcopy(result)
        result['properties']['cleanup_review'] = schema()
        result['required'].append('cleanup_review')
    return result


def mesh_file(state, attempt, name):
    from .contracts import contained_file
    path = contained_file(state.directory,
        'attempts/' + attempt['id'] + '/workspace/cases/' + state.spec['case_id'] + '/' + name)
    if not attempt.get('files', {}).get(name) or digest(path) != attempt['files'][name]:
        raise ValueError('Cleanup visual mesh source missing or changed')
    return path


def source_attempt(state, attempt):
    identity = attempt['dependencies'].get('trellis')
    source = next((row for row in state.data['attempts'] if row['id'] == identity), None)
    if not source or source['status'] != 'accepted' or state.data['current'].get('trellis') != identity:
        raise ValueError('Cleanup requires the current accepted TRELLIS source')
    return source


def verify_comparison(state, attempt):
    from .diagnostic_delivery import source as diagnostic_source, regular, DeliveryError
    try:
        source = source_attempt(state, attempt)
        mesh_file(state, source, SOURCE)
        mesh_file(state, attempt, MESH)
        if attempt['files'].get(SOURCE) != source['files'][SOURCE]:
            raise ValueError('Cleanup workspace lost its immutable upstream mesh')
        binding_record = attempt.get('cleanup_visual') or {}
        record = next((row for row in state.data['diagnostics'] if row['id'] == binding_record.get('diagnostic')), None)
        if not record or record.get('status') != 'completed' or record.get('B_available'):
            raise ValueError('Cleanup comparison is missing or unauthorized')
        value, checksum = diagnostic_source(state, record)
        expected_sources = {'trellis': source['files'][SOURCE], 'cleanup': attempt['files'][MESH]}
        if ({key: row.get('sha256') for key, row in value.get('sources', {}).items()} != expected_sources
                or set(value.get('cameras', {})) != set(VIEWS)
                or value.get('geometry_changed') is not False or value.get('GT_used') is not False
                or value.get('B_read') is not False):
            raise ValueError('Cleanup comparison source/camera contract changed')
        if value.get('media') != ['/work/shaded.png', '/work/silhouette.png']:
            raise ValueError('Both cleanup shaded and silhouette sheets are required')
        images = []
        from PIL import Image
        for name in ('work/shaded.png', 'work/silhouette.png'):
            path = regular(state.directory, Path('diagnostics') / record['id'] / 'sandbox' / name)
            if digest(path) != record['artifact_files'].get(name):
                raise ValueError('Cleanup comparison pixels changed')
            with Image.open(path) as pixels:
                pixels.verify()
            images.append(path)
        from .technical_revision import cleanup_policy
        expected = dict(diagnostic=record['id'], source_attempt=source['id'],
            source_artifact=source['artifact_hash'], artifact=attempt['artifact_hash'],
            source_sha256=checksum, images={str(path.relative_to(state.directory)): digest(path) for path in images},
            policy=cleanup_policy(state, attempt) or binding())
        if binding_record != dict(expected, token=object_hash(expected)):
            raise ValueError('Cleanup comparison version binding changed')
        return binding_record, record, images
    except (OSError, ValueError, KeyError, StopIteration) as error:
        raise DeliveryError('Cleanup visual evidence failure; preserve geometry: ' + str(error)) from error


def prepare(backend, attempt):
    state = backend.state
    if not enabled(state) or attempt['stage'] != 'cleanup' or not attempt['receipt'].get('hard_pass'):
        return
    if attempt.get('cleanup_visual'):
        verify_comparison(state, attempt)
        return
    from .diagnostic_delivery import source as diagnostic_source, DeliveryError
    try:
        source = source_attempt(state, attempt)
        record = backend.diagnostic('trellis', kind='render_views',
            parameters=dict(stages=['trellis', 'cleanup'], views=VIEWS), automatic_cleanup_comparison=True)
        if record.get('status') != 'completed':
            raise ValueError('Comparison renderer did not complete')
        _, checksum = diagnostic_source(state, record)
        images = {str(Path('diagnostics') / record['id'] / 'sandbox' / name): record['artifact_files'][name]
            for name in ('work/shaded.png', 'work/silhouette.png')}
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise DeliveryError('Cleanup comparison evidence failed; repair delivery, not geometry: ' + str(error)) from error
    bound = dict(diagnostic=record['id'], source_attempt=source['id'], source_artifact=source['artifact_hash'],
        artifact=attempt['artifact_hash'], source_sha256=checksum, images=images, policy=binding())
    attempt['cleanup_visual'] = dict(bound, token=object_hash(bound))
    verify_comparison(state, attempt)
    state.commit()


def validate(state, report, accepting):
    contracts.validate(report, schema(), 'cleanup_review')
    attempt = state.latest('cleanup')
    comparison, _, _ = verify_comparison(state, attempt)
    if report['comparison'] != comparison['token'] or report['source_attempt'] != comparison['source_attempt']:
        raise ValueError('Review must use the supplied current cleanup comparison')
    checks = {row['check']: row for row in report['checks']}
    if set(checks) != set(CHECKS):
        raise ValueError('Review every cleanup visual check exactly once')
    if accepting and (not attempt['receipt'].get('hard_pass')
            or any(row['status'] in ('fail', 'unresolved') for row in checks.values())
            or any(checks[name]['status'] != 'pass' for name in ('body', 'surface', 'preservation'))):
        raise ValueError('Visible cleanup damage, missing evidence or technical failure cannot pass')


def record_review(state, attempt, report, result):
    attempt['cleanup_review']['policy'] = binding()
    if result['status'] == 'rejected' and any(row['status'] == 'fail' for row in report['checks']):
        from . import evidence_handoff
        identity = attempt['cleanup_visual']['diagnostic']
        state.data['pending'] = dict(kind='escalation', source_role='trellis', from_stage='cleanup',
            target_stage='cleanup', reason='Visible cleanup damage rejected; global chooses correction or source-based redo.',
            evidence_ids=[attempt['id'], identity], cleanup_review=copy.deepcopy(report))
        evidence_handoff.publish(state, 'trellis', [identity])
        state.data['events'].append(dict(kind='cleanup_visual_rejected', attempt=attempt['id'], diagnostic=identity))
        state.commit()


def rewrite_rules(text, state):
    if not active(state):
        return text
    return text + '\n\n' + INSTRUCTIONS


def enrich(messages, state, role):
    if not active(state) or role not in ('trellis', 'global'):
        return messages
    attempt = state.latest('cleanup')
    if not attempt or attempt.get('status') == 'invalidated' or not attempt.get('receipt', {}).get('hard_pass'):
        return messages
    comparison, record, images = verify_comparison(state, attempt)
    if role == 'global':
        from .evidence_handoff import authorized, publish
        pending = state.data.get('pending') or {}
        if (attempt.get('status') == 'rejected' and attempt.get('cleanup_review', {}).get('verdict') == 'rejected'
                and pending.get('from_stage', pending.get('stage')) == 'cleanup'
                and pending.get('source_role') == 'trellis'
                and record['id'] not in pending.get('diagnostic_ids', [])):
            publish(state, 'trellis', list(pending.get('diagnostic_ids', [])) + [record['id']])
            state.commit()
        if (record['id'] not in pending.get('diagnostic_ids', [])
                or not authorized(state, role, record)):
            raise PermissionError('Cleanup comparison was not handed to global')
    import diagnostic_delivery_v1 as delivery
    output = copy.deepcopy(messages)
    if 'rule_delivery_v1' not in state.spec:
        output[0]['content'] = rewrite_rules(output[0]['content'], state)
    unwanted = set()
    from .trellis_use import verified_file
    for owner, name in ((attempt, 'inspection/mesh_views.jpg'), (attempt, 'inspection/before/mesh_views.jpg')):
        if name in owner.get('files', {}):
            unwanted.add(delivery.image_message(verified_file(state, owner, name, image=True)).get('image_url'))
    for message in output:
        if isinstance(message.get('content'), list):
            message['content'] = [part for part in message['content']
                if part.get('type') != 'input_image' or part.get('image_url') not in unwanted]
    content = [dict(type='input_text', text=delivery.json.dumps(dict(cleanup_comparison=comparison,
        labels='Top: BEFORE accepted TRELLIS; bottom: AFTER cleanup. Same cameras, scale and settings.',
        checks=list(CHECKS), automatic_acceptance=False,
        visual_recovery_evidence=[dict(identity=record['id'], path='work/' + path.name,
            sha256=digest(path)) for path in images]), ensure_ascii=False))]
    existing = {part.get('image_url') for message in output if isinstance(message.get('content'), list)
        for part in message['content'] if part.get('type') == 'input_image'}
    for image in images:
        part = delivery.image_message(image)
        if part.get('image_url') not in existing:
            content.append(part)
            existing.add(part.get('image_url'))
    output.append(dict(role='user', content=content))
    return output
