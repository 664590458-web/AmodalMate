import copy
from pathlib import Path

import workflow_contracts_v1 as contracts

from .storage import digest


POLICY = 'evidence_led_pre_solid_repair_v1'
INSTRUCTIONS = '''Prefer repairing supported geometry before expensive solid conversion, not repairing
voxelization damage by default. During the existing TRELLIS and cleanup visual review, compare the
current mesh with authorized MM/input evidence: main planes and contours, supported steps, openings,
curves, and spurious layers or connections. If a concrete material discrepancy is visible, reject it
and consider existing operation=novel geometric correction before regeneration or voxel rebuilding.
Use measured planes/contours/parametric surfaces only where the images and current mesh support them;
preserve real apertures, relief and curved features. Never replace every object with a box or invent
hidden geometry. No B/GT access, new role, mandatory diagnostic, numerical quality veto or extra
review is introduced. Open boundaries or component counts alone do not fail TRELLIS/cleanup, and
cleanup need not already be a closed solid. A clean visually supported result can pass unchanged.
At solid preparation, inspect the existing source evidence first. Preserve a Boolean-usable solid;
otherwise consider bounded local repair or evidence-grounded custom reconstruction from accepted
cleanup before choosing voxelization of layered/open surfaces. This is agent-owned route guidance,
not a requirement to attempt a repair or exhaust it before rollback. An authored cleanup-source
solid repair uses /input/outputs/official_geometry_standard/G4/raw.npz, writes /work/repaired.npz
in native coordinates, and still requires independent Boolean/export checks and before/after visual
review. Source-based reconstruction is not permission to change supported shape for cheap execution.
If the source itself has a material defect, global may return to the responsible upstream stage
under existing recovery limits. A fast execution or a closed output is never proof of visual quality.
Do not carry a known major defect forward merely because solid or assembly might repair it later.'''

SURFACE_INSTRUCTIONS = '''SOURCE-SUPPORTED SURFACE CORRECTION: during the existing TRELLIS and cleanup
review submit surface_review. Inspect face, edge and oblique views against observed A and accepted MM:
check principal surfaces as well as the outer silhouette. Explicitly assess raised pads, rear steps,
embossed relief, spikes and extra layers. An unchanged outline does not make a visibly distorted
principal surface acceptable. A feature appearing in the generated mesh alone is NOT input support
and must not silently become a protected real feature at cleanup or solid preparation.
For supported_feature identify positive observed/MM evidence, not mere absence of disproof. If a
structurally significant protrusion remains uncertain, report unresolved_structure, reject and use
targeted evidence before deciding correction; uncertainty is not permission either to preserve it
as truth or to flatten it blindly. Genuine supported bosses, ribs, apertures and curved surfaces stay.
When abnormal_geometry is established, reject the current artifact and choose correct_mesh with
body_assessment.classification=main_shape_defect and repair_action=mesh_geometry. This initiates the
existing geometric correction route now, before cleanup/solid, rather than treating it as optional
future work. Use existing novel code after method retrieval and an evidence-grounded plan. If safe
correction is infeasible, explain the concrete blocker and request global recovery under existing
limits; no compulsory failed edit, new retry allowance or automatic regeneration.
For a supported planar body, fit the current principal plane and bound the abnormal region; clip or
project only the unsupported extension while preserving contour, thickness, side walls and openings.
If clipping leaves layered/open junctions, consider source-contour and fitted-surface reconstruction
with explicit boundary stitching, not an invented stock shape or indiscriminate smoothing. All
parameters come from current authorized evidence, never historical case coordinates or B/GT.
The corrected mesh must receive the existing independent inspection and before/after visual review.
Ordinary acceptable roughness needs no edit or numerical certification. No universal plane-residual,
height or percentage threshold is introduced. Clean meshes can pass unchanged. Cleanup preservation
alone cannot excuse inherited anomalous structure. Global receives the same structured finding and
must not promote unresolved generated detail to a protected feature. Code enforces evidence binding
and decision consistency, not image interpretation; do not relabel a confirmed defect to bypass repair.'''

FIELD = 'surface_review'
STAGES = ('trellis', 'cleanup')
MESH_FILES = dict(trellis='outputs/G4/raw.npz', cleanup='outputs/official_geometry_standard/G4/raw.npz')
BLOCKING = ('abnormal_geometry', 'unresolved_structure')
REVIEW = contracts.closed(dict(
    artifact=contracts.NONEMPTY, artifact_hash=contracts.NONEMPTY, reference_mm=contracts.NONEMPTY,
    finding=contracts.field('string', enum=['clean', 'acceptable_roughness', 'supported_feature', *BLOCKING]),
    location=contracts.NONEMPTY, evidence=contracts.EVIDENCE,
    support=contracts.field('string', enum=['observed_or_mm', 'generated_mesh_only', 'not_applicable']),
    decision=contracts.field('string', enum=['retain', 'correct_mesh', 'targeted_evidence', 'request_global_recovery']),
    repair_blocker=contracts.field('string')),
    required=['artifact', 'artifact_hash', 'reference_mm', 'finding', 'location', 'evidence', 'support', 'decision'])


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(spec):
    if POLICY not in spec:
        return False
    if spec[POLICY] != binding():
        raise ValueError('Pre-solid geometry guidance requires its exact frozen binding')
    return True


def action_schema(state, role, action, result):
    if enabled(state.spec) and role == 'trellis' and action == 'review_stage' and state.next_stage() in STAGES:
        result = copy.deepcopy(result)
        result['properties'][FIELD] = copy.deepcopy(REVIEW)
        result['properties'][FIELD]['description'] = SURFACE_INSTRUCTIONS
        result['required'].append(FIELD)
    return result


def validate(state, role, action, arguments):
    if not enabled(state.spec):
        return None
    stage = arguments.get('stage', state.next_stage())
    if action in ('execute_stage', 'execute_known') and stage in ('cleanup', 'scale', 'solid'):
        required = ('trellis',) if stage == 'cleanup' else STAGES
        for source_stage in required:
            source = state.latest(source_stage)
            if source and source['status'] == 'accepted':
                record = source.get(FIELD, {})
                if (record.get('binding') != binding() or record.get('artifact_hash') != source.get('artifact_hash')
                        or record.get('report', {}).get('finding') in BLOCKING or not record.get('accepted')):
                    raise contracts.ContractError(FIELD, 'Current ' + source_stage + ' needs its bound surface review before downstream execution; no implicit legacy acceptance', REVIEW)
    if action != 'review_stage' or stage not in STAGES:
        return None
    if role != 'trellis':
        raise PermissionError('Only TRELLIS reviews its source-supported surface geometry')
    report = arguments.get(FIELD)
    contracts.validate(report, REVIEW, FIELD)
    attempt, reference = state.latest(stage), state.latest('mm')
    if (not attempt or report['artifact'] != attempt['id'] or report['artifact_hash'] != attempt.get('artifact_hash')
            or not reference or reference['status'] != 'accepted' or report['reference_mm'] != reference['id']):
        raise contracts.ContractError(FIELD, 'Surface review requires the current artifact/hash and accepted MM, not stale or cross-role evidence', REVIEW)
    accepting = all(arguments.get('verdicts', {}).values())
    finding, decision = report['finding'], report['decision']
    body = arguments.get('body_assessment', {})
    if finding in BLOCKING:
        if accepting or body.get('classification') not in ('main_shape_defect', 'unresolved'):
            raise contracts.ContractError(FIELD, 'Abnormal or unresolved structure must be rejected and routed to geometry correction, not relabeled local_detail', REVIEW)
        permitted = ('correct_mesh', 'request_global_recovery') if finding == 'abnormal_geometry' else ('targeted_evidence', 'request_global_recovery')
        if decision not in permitted:
            raise contracts.ContractError(FIELD, 'Confirmed anomalous structure requires correction; unresolved structure requires targeted evidence', REVIEW)
        expected = {'correct_mesh': 'mesh_geometry', 'targeted_evidence': 'diagnose_geometry',
            'request_global_recovery': 'targeted_regeneration'}[decision]
        if body.get('repair_action') != expected:
            raise contracts.ContractError(FIELD, 'Surface decision and body repair_action must expose the same existing recovery route', REVIEW)
        if decision == 'request_global_recovery' and (not report.get('repair_blocker', '').strip() or not body.get('repair_reason', '').strip()):
            raise contracts.ContractError(FIELD, 'Request global recovery with a concrete repair blocker; do not force an unsafe edit', REVIEW)
    elif decision != 'retain':
        raise contracts.ContractError(FIELD, 'A clean or supported surface cannot simultaneously request defect correction', REVIEW)
    if finding == 'supported_feature' and report['support'] != 'observed_or_mm':
        raise contracts.ContractError(FIELD, 'Generated mesh alone does not establish a supported real feature', REVIEW)
    if finding == 'clean' and report['support'] != 'not_applicable':
        raise contracts.ContractError(FIELD, 'No identified surface feature uses support=not_applicable', REVIEW)
    if accepting:
        mesh_hash = attempt.get('files', {}).get(MESH_FILES[stage])
        for previous in state.data['attempts']:
            same_mesh = mesh_hash and previous.get('files', {}).get(MESH_FILES[stage]) == mesh_hash
            if previous['stage'] != stage or not (same_mesh or previous.get('artifact_hash') == attempt['artifact_hash']):
                continue
            records = [previous.get(FIELD, {}), *previous.get(FIELD + '_history', [])]
            if any(record.get('report', {}).get('finding') == 'abnormal_geometry' for record in records):
                raise contracts.ContractError(FIELD, 'Unchanged confirmed abnormal geometry cannot pass by rewriting the review; correct or replace the bound artifact', REVIEW)
    return copy.deepcopy(report)


def record(state, stage, report, accepting):
    attempt = state.latest(stage)
    if attempt.get(FIELD):
        attempt.setdefault(FIELD + '_history', []).append(copy.deepcopy(attempt[FIELD]))
    reference = state.latest('mm')
    attempt[FIELD] = dict(report=copy.deepcopy(report), artifact_hash=attempt['artifact_hash'],
        binding=binding(), accepted=accepting, reference_mm_hash=reference.get('artifact_hash'),
        mesh_sha256=attempt.get('files', {}).get(MESH_FILES[stage]),
        visual_bindings={name: checksum for name, checksum in attempt.get('files', {}).items()
            if name in ('inspection/observed.png', 'inspection/MM.png', 'inspection/mesh_views.jpg')})


def context(state):
    records = []
    if not getattr(state, 'data', {}).get('current'):
        return records
    for stage in STAGES:
        attempt = state.latest(stage)
        if attempt and attempt.get(FIELD):
            records.append(dict(stage=stage, artifact=attempt['id'], status=attempt['status'], **copy.deepcopy(attempt[FIELD])))
    return records
