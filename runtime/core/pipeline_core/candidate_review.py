import copy
import math

from common import read
import workflow_contracts_v1 as contracts
from .continuation import enabled as continuation_enabled

VERSION = 'geometry_candidate_v1'
MESH_STAGES = ('trellis', 'solid', 'repair')
CATEGORIES = ('main_shape', 'surfaces', 'openings', 'patterns', 'preservation')
KINDS = {'plane': 0.02, 'circle': 0.05, 'cylinder': 0.05, 'symmetry': 0.03,
    'spacing': 0.03, 'straightness': 0.02, 'body_deviation': 0.03, 'axis_angle': 5.0}
MESH_FILES = {'trellis': 'outputs/G4/raw.npz', 'solid': 'outputs/solid_repair_final/raw.npz',
    'repair': 'outputs/stage_repair/repaired.npz'}
TEXT = contracts.field('string', minLength=12, maxLength=1600)
IDS = contracts.field('array', items=contracts.NONEMPTY, minItems=1, maxItems=8, uniqueItems=True)
GEOMETRY_REVIEW = contracts.closed(dict(
    reference_mm=contracts.NONEMPTY,
    categories=contracts.field('array', minItems=5, maxItems=5, items=contracts.closed(dict(
        category=contracts.field('string', enum=list(CATEGORIES)),
        status=contracts.field('string', enum=['pass', 'fail', 'unresolved', 'not_applicable']),
        evidence=TEXT, evidence_ids=IDS,
        metric_ids=contracts.field('array', items=contracts.NONEMPTY, maxItems=16, uniqueItems=True)))),
    preservation=contracts.field('string', enum=['preserved', 'degraded', 'uncertain']),
    unresolved_critical=contracts.TEXTS))
CANDIDATE_REVIEW = contracts.closed(dict(
    selected_id=contracts.NONEMPTY, selection_reason=TEXT,
    alternatives=contracts.field('array', minItems=1, maxItems=4, items=contracts.closed(dict(
        id=contracts.NONEMPTY,
        connection_type=contracts.field('string', enum=['fixed', 'revolute', 'prismatic', 'static_contact', 'custom', 'unresolved']),
        confidence=contracts.field('string', enum=['high', 'medium', 'low']),
        evidence_ids=IDS, support=TEXT,
        contradictions=contracts.TEXTS,
        deformation=contracts.field('string', enum=['none', 'local', 'global']),
        disposition=contracts.field('string', enum=['selected', 'rejected', 'unresolved', 'alternative']),
        reason=TEXT))),
    distinguishing_evidence_ids=contracts.field('array', items=contracts.NONEMPTY, maxItems=8, uniqueItems=True),
    single_hypothesis_reason=contracts.field('string', maxLength=1600),
    trial_plan=contracts.closed(dict(interface_basis=TEXT, connection_hypothesis=TEXT,
        method_source=contracts.field('string', enum=['novel', 'adapted', 'reused']),
        execution=TEXT, validation=TEXT,
        ranked_candidates=contracts.field('array', items=contracts.NONEMPTY, minItems=1, maxItems=4, uniqueItems=True)))))

INSTRUCTIONS = '''Geometry regularization and evidence-ranked connection selection are mandatory for this version.
Scale calibration, physical units, B/GT isolation, collision tolerances and generation quotas are UNCHANGED.
TRELLIS: compare observed A, accepted MM and actual multiview 3D. Supported whole-body geometric correction is
allowed: fit/rebuild planes, consistent thickness, straight boundaries, circular/cylindrical openings, symmetric
or repeated feature groups. You may rebuild mesh connectivity. Do not restrict correction to bridging cracks.
MM hidden details are hypotheses, not exact truth. Preserve genuinely asymmetric slots/offset holes. Unsupported
regularity must be not_applicable with specific evidence, not imposed as a stock primitive. A supported crooked
hole group or distorted principal contour is NOT an exempt local detail. Reject then use novel mesh repair;
regenerate only with an explicit reason. Do not deform the whole body just to make a B pairing succeed.
At review_stage for trellis/solid/repair provide geometry_review (also on rejection). Cover all five categories:
main_shape, surfaces, openings, patterns, preservation. Cite current evidence, reference_mm=<accepted MM id>.
Rejecting can report fail/unresolved without measurements. Accepting requires no unresolved critical defect,
preservation=preserved, main_shape and preservation=pass. Applicable surfaces/openings/patterns require measured
metric_ids in successful current diagnose output /work/diagnosis.json under geometry_metrics=[...]. Each metric:
{id, kind, source_mesh_sha256, error, reference_length, units, support}. source_mesh_sha256 MUST be the SHA256
of the actual current stage .npz bytes loaded from /input/outputs (NOT the whole artifact hash). Compute error
from real mesh samples/sections, never assign desired constants. kind is plane/circle/cylinder/symmetry/spacing/
straightness/body_deviation/axis_angle. error is nonnegative measured maximum or 95th-percentile absolute
residual (identify which and samples in support); reference_length is the measured relevant feature size in
the SAME units: hole radius for circle/cylinder, thickness for plate plane, group span for spacing/symmetry,
body span for straightness/body_deviation. units=native or mm, axis_angle uses degrees and reference_length=1.
Loose normalized upper limits: plane/straightness 2%, circle/cylinder 5%, symmetry/spacing/body_deviation 3%;
axis_angle 5 degrees. Numerical roundoff is tolerated. Do not inflate reference size or drop contrary samples.
The diagnostic geometry_metrics[].support field must be either a descriptive string of at least 12 characters,
or an object containing samples=<positive integer measured sample count>. Additional mesh_samples,
image_boundary_samples, selection and statistic fields are allowed but do not replace the required samples key.
This field belongs to the diagnostic output, not review prose. If its format is rejected, the owner must produce
a fresh current-mesh read-only diagnostic with correctly declared actual coverage; do not rewrite frozen evidence,
invent sample counts, regenerate geometry or repeatedly paraphrase the review to repair diagnostic metadata.
If supported geometry fails, change geometry or revisit the hypothesis, not the measurement to hide failure.
Keep geometry_metrics small and cite its diagnostic id in the corresponding category. Checking a fitted circle
center or an inscribed free disk alone does NOT measure the actual hole wall's circularity/coaxiality.
Downstream repair must include a body_deviation or straightness metric against the approved preserved body,
plus before/after visual judgment. Better fit cannot excuse a bowed outer frame. No new manufacturing precision.
ASSEMBLY: attachment_type planar_mount is an executor family, NOT evidence that the intended joint is fixed.
First compare fixed/revolute/prismatic connection hypotheses, then participating holes/surfaces. Multiple holes
are simultaneously constrained only when a fixed multi-hole connection is supported. Preserve pivot/slide relation.
Use candidate_review at accepted candidate review. Compare actual evidence, required features, whole-body
orientation and deformation cost. High/medium/low are ordinal judgments, NOT calibrated probabilities.
An executable accepted candidates.json must contain ONLY the selected candidate (1 entry). Other evaluated
hypotheses remain in candidate_review.alternatives with concrete support/counterevidence. Select the best-supported
executable connection, contradictions empty, no global deformation. Retain other reasonable alternatives without
inventing rejection evidence. Equal confidence permits a reasoned tie-break and trial, not a uniqueness claim.
Include trial_plan with current interface basis, executable hypothesis, method source, execution and validation
protocol and ranked candidate IDs. Novel methods are permitted, subject to the unchanged independent checks.
If none is credible, diagnose or return to the responsible producer; never force the highest of bad choices.
Global solid/final approval must verify these recorded reviews remain bound to current artifacts. Numerical
acceptance does not replace connection identity and body preservation. Do not access hidden GT.
'''


def enabled(state):
    return getattr(state, 'spec', {}).get('workflow_convergence_v1', {}).get('geometry_candidate_checks') == VERSION


def accepts(args):
    verdicts = args.get('verdicts')
    return bool(verdicts) and all(value is True for value in verdicts.values())


def evidence(state, identities):
    from task_card import evidence as current_evidence, references
    references(identities, current_evidence(state), required=True)


def metrics(state, attempt, identities):
    result = {}
    source_hash = attempt.get('files', {}).get(MESH_FILES[attempt['stage']])
    if not source_hash:
        raise ValueError('Current mesh digest missing; independent geometry measurement cannot bind')
    for row in state.data.get('diagnostics', []):
        if row['id'] not in identities or row.get('status') != 'completed' or row.get('scope') != state.scope():
            continue
        from .diagnostic_evidence import metric_findings
        findings = metric_findings(state, row)
        for metric in findings.get('geometry_metrics', []):
            if metric.get('source_mesh_sha256') != source_hash:
                continue
            identity = metric.get('id')
            if not isinstance(identity, str) or not identity or identity in result:
                raise ValueError('Geometry metrics need unique nonempty IDs')
            kind = metric.get('kind')
            error, length = metric.get('error'), metric.get('reference_length')
            if (kind not in KINDS or type(error) not in (float, int) or type(length) not in (float, int)
                    or not math.isfinite(error) or not math.isfinite(length) or error < 0 or length <= 0):
                raise ValueError('Invalid finite geometric residual or measured reference dimension')
            units = metric.get('units')
            if units not in ('mm', 'native', 'degrees') or (kind == 'axis_angle') != (units == 'degrees'):
                raise ValueError('Geometry residual units do not match kind')
            if kind == 'axis_angle' and length != 1:
                raise ValueError('Angular metric reference_length must be one')
            support = metric.get('support')
            described = isinstance(support, str) and len(support.strip()) >= 12
            sampled = isinstance(support, dict) and type(support.get('samples')) is int and support['samples'] > 0
            if not (described or sampled):
                raise ValueError(row['id'] + '.geometry_metrics[' + identity + '].support: '
                    'use a descriptive string of at least 12 characters or an object with samples as a positive integer. '
                    'mesh_samples/image_boundary_samples alone do not satisfy this field. '
                    'Produce a fresh current-mesh read-only diagnostic with measured coverage; editing review prose cannot fix it.')
            result[identity] = dict(metric, diagnostic_id=row['id'],
                passed=error / length <= KINDS[kind] + 1e-9)
    return result


def validate_geometry(state, report, accepting):
    from . import agent_quality
    if state.next_stage() == 'repair' and agent_quality.enabled(state):
        return agent_quality.validate_geometry(state, report, accepting)
    from . import solid_use, trellis_use
    if state.next_stage() == 'trellis' and trellis_use.enabled(state):
        return trellis_use.validate_geometry(state, report, accepting)
    if state.next_stage() == 'solid' and solid_use.enabled(state):
        return solid_use.validate_geometry(state, report, accepting)
    import review_efficiency_v1 as efficiency
    if efficiency.enabled(state):
        return efficiency.validate_review(state, report, accepting, _validate_geometry_legacy)
    return _validate_geometry_legacy(state, report, accepting)


def _validate_geometry_legacy(state, report, accepting):
    contracts.validate(report, GEOMETRY_REVIEW, 'geometry_review')
    mm = state.latest('mm')
    if not mm or mm['status'] != 'accepted' or report['reference_mm'] != mm['id']:
        raise ValueError('Geometry review must compare the current accepted MM')
    categories = {row['category']: row for row in report['categories']}
    if set(categories) != set(CATEGORIES):
        raise ValueError('Cover each of the five geometry categories exactly once')
    for row in categories.values():
        evidence(state, row['evidence_ids'])
    if not accepting:
        return
    if (report['unresolved_critical'] or report['preservation'] != 'preserved'
            or any(row['status'] in ('fail', 'unresolved') for row in categories.values())
            or any(categories[name]['status'] != 'pass' for name in ('main_shape', 'preservation'))):
        raise ValueError('Unresolved or degraded supported body cannot pass; reject and repair/route upstream')
    attempt = state.latest(state.next_stage())
    for name, row in categories.items():
        measured = metrics(state, attempt, row['evidence_ids']) if row['metric_ids'] else {}
        if any(identity not in measured or not measured[identity]['passed'] for identity in row['metric_ids']):
            raise ValueError('Missing, stale or failing measured regularity; reject geometry instead of declaring pass')
        if row['status'] == 'pass' and name in ('surfaces', 'openings', 'patterns') and not row['metric_ids']:
            raise ValueError('Applicable regular geometry requires current measured residuals')
        if name == 'preservation' and attempt['stage'] == 'repair':
            if not any(measured[identity]['kind'] in ('body_deviation', 'straightness') for identity in row['metric_ids']):
                raise ValueError('Downstream repair requires measured whole-body preservation')


def validate_candidates(state, report):
    from . import candidate_selection
    if candidate_selection.enabled(state):
        return candidate_selection.validate(state, report)
    if not continuation_enabled(state):
        from geometry_candidate_v1 import validate_candidates as legacy
        return legacy(state, report)
    contracts.validate(report, CANDIDATE_REVIEW, 'candidate_review')
    attempt = state.latest('candidates')
    actual = ((attempt.get('receipt') or {}).get('evidence') or {}).get('candidates', [])
    if len(actual) != 1 or actual[0]['id'] != report['selected_id']:
        raise ValueError('Freeze only the selected supported candidate; retain alternatives in candidate_review')
    alternatives = report['alternatives']
    if len({row['id'] for row in alternatives}) != len(alternatives):
        raise ValueError('Candidate hypotheses must have distinct IDs')
    selected = [row for row in alternatives if row['disposition'] == 'selected']
    if len(selected) != 1 or selected[0]['id'] != report['selected_id']:
        raise ValueError('Exactly one selected connection hypothesis is required')
    chosen = selected[0]
    if (chosen['connection_type'] == 'unresolved'
            or chosen['contradictions'] or chosen['deformation'] == 'global'):
        raise ValueError('Highest-ranked alone is insufficient: resolve relation and contradictions without body warping')
    for row in alternatives:
        evidence(state, row['evidence_ids'])
    ranking = report['trial_plan']['ranked_candidates']
    if ranking[0] != chosen['id'] or set(ranking) != {row['id'] for row in alternatives if row['disposition'] != 'rejected'}:
        raise ValueError('Rank the selected hypothesis first and retain all non-rejected alternatives')
    if report['distinguishing_evidence_ids']:
        evidence(state, report['distinguishing_evidence_ids'])


def before_action(state, action, args):
    if not enabled(state):
        return None
    geometry = args.pop('geometry_review', None)
    candidate = args.pop('candidate_review', None)
    cleanup = args.pop('cleanup_review', None)
    solid_comparison = args.pop('solid_comparison', None)
    stage = args.get('stage', (state.data.get('pending') or {}).get('stage'))
    from . import solid_preparation
    if action == 'review_stage' and stage == 'solid' and solid_preparation.enabled(state.spec):
        solid_preparation.validate_review(state, solid_comparison, accepts(args))
    elif solid_comparison is not None:
        raise ValueError('Solid comparison review requires its explicitly bound stage')
    from . import cleanup_visual
    if action == 'review_stage' and stage == 'cleanup' and cleanup_visual.enabled(state):
        if geometry is not None or candidate is not None:
            raise ValueError('Cleanup uses its visual review, not numerical certification')
        cleanup_visual.validate(state, cleanup, accepts(args))
        return dict(kind='cleanup_review', report=copy.deepcopy(cleanup), stage=stage)
    if cleanup is not None:
        raise ValueError('Cleanup review requires its bound stage')
    if action == 'review_stage' and stage in MESH_STAGES:
        validate_geometry(state, geometry, accepts(args))
        import review_efficiency_v1 as efficiency
        from . import solid_use
        display = stage == 'solid' and solid_use.enabled(state)
        from .agent_quality import enabled as quality_enabled
        quality = stage == 'repair' and quality_enabled(state)
        captured = efficiency.capture_metrics(state, geometry, state.latest(stage)) if efficiency.enabled(state) and not display and not quality else {}
        record = dict(kind='geometry_review', report=copy.deepcopy(geometry), stage=stage, measurements=captured)
        if solid_comparison is not None:
            record['solid_comparison'] = copy.deepcopy(solid_comparison)
        if efficiency.enabled(state) and not display and not quality:
            efficiency.stage_review(state, record, state.latest(stage))
        if quality:
            from .agent_quality import stage_review
            stage_review(state, record, state.latest(stage))
        return record
    if action == 'review_stage' and stage == 'candidates' and accepts(args):
        validate_candidates(state, candidate)
        from . import candidate_selection
        if candidate_selection.enabled(state):
            candidate_selection.validate_feedback(candidate, args.get('downstream_feedback'))
        return dict(kind='candidate_review', report=copy.deepcopy(candidate), stage=stage)
    if geometry is not None or candidate is not None:
        raise ValueError('Geometry/candidate review belongs only to its corresponding stage review')
    if action == 'approve_handoff' and args.get('accepted') is True and stage in ('solid', 'assembly'):
        if solid_preparation.enabled(state.spec):
            solid_preparation.assert_handoff(state)
        if stage == 'assembly':
            from .candidate_selection import require_final_geometry
            require_final_geometry(state)
        import review_efficiency_v1 as efficiency
        from . import solid_use, assembly_display
        display = stage == 'assembly' and assembly_display.enabled(state)
        if display:
            solid = state.latest('solid') or {}
            if (solid.get('status') != 'accepted' or not solid.get('geometry_review')
                    or solid['geometry_review'].get('artifact_hash') != solid.get('artifact_hash')):
                raise ValueError('Display completion still requires the current accepted upstream solid review')
        elif solid_use.enabled(state):
            solid_use.assert_handoff(state)
        elif efficiency.enabled(state):
            efficiency.assert_final_handoff(state)
        needed = [('solid', 'geometry_review')] if stage == 'solid' else [('candidates', 'candidate_review')]
        if stage == 'assembly':
            repair = state.latest('repair')
            needed += [('repair' if repair and repair['status'] == 'accepted' else 'solid', 'geometry_review')]
        for required_stage, key in needed:
            attempt = state.latest(required_stage)
            record = attempt.get(key) if attempt else None
            if (not record or record.get('verdict') != 'accepted' or attempt.get('status') != 'accepted'
                    or record['artifact_hash'] != attempt.get('artifact_hash')):
                raise ValueError('Current measured geometry and selected connection review required for handoff')
    return None


def after_action(state, record, result):
    if record and result.get('status') in ('accepted', 'rejected'):
        attempt = state.latest(record['stage'])
        attempt[record['kind']] = dict(report=record['report'], artifact_hash=attempt['artifact_hash'],
            verdict=result['status'], version=VERSION)
        if record['kind'] == 'cleanup_review':
            from .cleanup_visual import record_review
            record_review(state, attempt, record['report'], result)
            return
        if record['kind'] == 'candidate_review' and continuation_enabled(state):
            attempt[record['kind']]['selection_policy'] = 'assembly_continuation_v1'
        if record['kind'] == 'candidate_review':
            from . import candidate_selection
            if candidate_selection.enabled(state):
                attempt[record['kind']]['selection_policy'] = candidate_selection.POLICY
                candidate_selection.route_after_review(state, attempt, result)
        import review_efficiency_v1 as efficiency
        from . import solid_use, trellis_use
        from .agent_quality import enabled as quality_enabled
        if record['stage'] == 'repair' and quality_enabled(state):
            attempt[record['kind']]['review_level'] = 'agent_led_quality'
            from .agent_quality import POLICY
            state.data.get('workflow', {}).get(POLICY, {}).pop('pending_review', None)
        elif record['stage'] == 'trellis' and trellis_use.enabled(state):
            trellis_use.record_review(state, record['report'], attempt)
        elif record['stage'] == 'solid' and solid_use.enabled(state):
            solid_use.record_review(state, record['report'], attempt, result['status'])
        elif record['kind'] == 'geometry_review' and efficiency.enabled(state):
            efficiency.record_review(state, record['report'], attempt, result['status'], record['measurements'])
            state.data['workflow'][efficiency.VERSION].pop('pending_review', None)
        if record.get('solid_comparison') is not None:
            from .solid_preparation import record_review
            record_review(state, attempt, record['solid_comparison'], result)


def schema(state, action, fields):
    if not enabled(state) or action != 'review_stage':
        return
    if state.next_stage() in MESH_STAGES:
        fields['geometry_review'] = copy.deepcopy(GEOMETRY_REVIEW)
        import review_efficiency_v1 as efficiency
        if efficiency.enabled(state):
            fields['geometry_review'] = efficiency.schema(GEOMETRY_REVIEW, state.next_stage())
    elif state.next_stage() == 'candidates':
        from . import candidate_selection
        if candidate_selection.enabled(state):
            fields['candidate_review'] = candidate_selection.schema()
        elif continuation_enabled(state):
            fields['candidate_review'] = copy.deepcopy(CANDIDATE_REVIEW)
        else:
            from geometry_candidate_v1 import CANDIDATE_REVIEW as legacy
            fields['candidate_review'] = copy.deepcopy(legacy)


def pilot_validation(state):
    if state.get('status') != 'complete':
        return False, 'Pilot has not completed'
    attempts = {row['id']: row for row in state['attempts']}
    required = [('trellis', 'geometry_review'), ('solid', 'geometry_review'), ('candidates', 'candidate_review')]
    repair = attempts.get(state['current'].get('repair'))
    if repair and repair['status'] == 'accepted':
        required.append(('repair', 'geometry_review'))
    for stage, key in required:
        attempt = attempts.get(state['current'].get(stage))
        record = attempt.get(key) if attempt else None
        if (not attempt or attempt.get('status') != 'accepted' or not record
                or record.get('version') != VERSION or record.get('verdict') != 'accepted'
                or record.get('artifact_hash') != attempt.get('artifact_hash')):
            return False, 'Missing current pilot check: ' + stage
    return True, 'Pilot complete with current geometry preservation and selected-connection reviews'


def allow_next(batch, plan, row):
    pilot = plan.get('geometry_candidate_pilot')
    if not pilot or row['run_name'] == pilot:
        return True
    from common import HERE, digest, save
    directory = HERE / 'runs' / pilot
    state = read(directory / 'state.json')
    passed, reason = pilot_validation(state)
    if passed:
        from artifact_retention_v1 import verify_delivery
        try:
            verify_delivery(directory, read(directory / 'delivery/manifest.json'))
        except (OSError, ValueError, KeyError) as error:
            passed, reason = False, 'Pilot delivery not verified: ' + str(error)
    save(batch / 'pilot_validation.json', dict(pilot=pilot, passed=passed, reason=reason,
        state_sha256=digest(directory / 'state.json'), version=VERSION, automatic_acceptance=False))
    if not passed:
        save(batch / 'queue_pause.json', dict(paused=True, reason=reason))
    return passed
