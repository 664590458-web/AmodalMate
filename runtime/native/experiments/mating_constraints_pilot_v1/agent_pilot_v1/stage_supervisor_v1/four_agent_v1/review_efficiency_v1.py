import copy
import json
from pathlib import Path

from common import OWNERS, STAGES, digest, object_hash, read, save
import workflow_contracts_v1 as contracts


VERSION = 'review_efficiency_v1'
DEFERABLE = ('surface_roughness', 'plane_deviation', 'redundant_sheet', 'mesh_topology')
CRITICAL = ('wrong_body', 'missing_structure', 'merged_openings', 'blocked_opening',
    'severe_deformation', 'material_continuity')
CLOSURE_KINDS = {'plane_deviation': ('plane',), 'surface_roughness': ('plane', 'body_deviation'),
    'redundant_sheet': ('body_deviation',), 'mesh_topology': ('body_deviation',),
    **{kind: ('body_deviation',) for kind in CRITICAL}}
TEXT = contracts.field('string', minLength=12, maxLength=1600)
IDS = contracts.field('array', items=contracts.NONEMPTY, minItems=1, maxItems=8, uniqueItems=True)
DEFECT = contracts.closed(dict(id=contracts.NONEMPTY,
    category=contracts.field('string', enum=['main_shape', 'surfaces', 'openings', 'patterns', 'preservation']),
    kind=contracts.field('string', enum=list(DEFERABLE + CRITICAL)), location=TEXT,
    source_mesh_sha256=contracts.NONEMPTY, evidence_ids=IDS,
    responsible_stage=contracts.field('string', enum=['trellis', 'cleanup', 'solid']),
    repair_plan=TEXT, resolution_check=TEXT,
    progress=contracts.field('string', enum=['new', 'improved', 'unchanged', 'worse']),
    metric_ids=contracts.field('array', items=contracts.NONEMPTY, maxItems=16, uniqueItems=True)))
RESOLUTION = contracts.closed(dict(id=contracts.NONEMPTY, evidence_ids=IDS, metric_ids=copy.deepcopy(IDS),
    explanation=TEXT))
APPLICABILITY = contracts.closed(dict(method_refs=contracts.field('array', minItems=1, maxItems=3,
    items=contracts.field('object')), evidence_ids=IDS, reason=TEXT))
INSTRUCTIONS = '''CURRENT TIERED REVIEW POLICY (supersedes the all-stages-final wording, not final quality):
At TRELLIS review use review_level=raw_admission. Main shape and supported principal structures must be correct.
Confirmed missing/merged/blocked openings, wrong body, severe deformation or unresolved principal material
continuity MUST be rejected. Ordinary local roughness, measured plane deviation, redundant nonprincipal sheets
or ordinary mesh topology may proceed ONLY with an explicit bounded repair plan and stable defect record.
List ALL known blocking defects once. Deferred defects belong to surfaces or preservation, never a principal
opening/group contradiction. Name location, current mesh SHA256, evidence, responsible cleanup/solid stage,
repair_plan and resolution_check. main_shape and preservation must still pass: local repair must preserve
supported structure. Missing measurements for an otherwise passing raw surface can be collected at solid;
missing evidence that the main structure exists is NOT a deferrable surface detail.
raw_admission is NOT final geometric acceptance. At solid and repair use review_level=geometry_final and
the unchanged full geometry requirements. Resolve every deferred defect using current measured metric_ids;
the controller blocks solid/final handoff if any remain. No changed mesh inherits old numerical passes.
Previously REJECTED, never-deferred defects may be reconciled at raw admission with resolutions, after
current observations establish their correction. This records raw reconciliation only, NOT final closure:
each remains a mandatory recheck on the final solid and any later final-reviewed mesh. Previously deferred
defects still close only at geometry_final. Retain every known raw defect ID: either reconcile it with current
passing evidence or, for an eligible local defect only, carry it in defects with its bounded repair plan.
Resolution evidence_ids name diagnostics; metric_ids name actual geometry_metrics[].id values, NEVER diagnostic
IDs. Every cited metric must carry defect_id equal to the resolved stable defect ID, use the current mesh hash,
pass its unchanged threshold, and measure that defect's property: plane_deviation requires plane; topology,
principal shape/material/opening defects require body_deviation plus current integrity/visual evidence.
A generic body fit alone cannot prove a blocked/merged opening is repaired. Confirm actual structure in the
current views and independent checks. If an existing diagnostic lacks these bindings, recompute one read-only
diagnostic covering all affected defects; do not mutate old evidence, invent metrics, or regenerate the mesh.
Keep stable defect IDs across attempts. Mark progress from current comparative evidence, not successful code
execution. For an existing defect ID, copy its category, kind and location exactly from the defect ledger;
do not paraphrase those identity fields. Put new observations in evidence, progress and resolution explanations.
After two distinct meshes without improvement, escalate for a concrete global responsibility decision;
this does not authorize regeneration, quota resets or timer-based cancellation.
The review_packet supplies existing views/checks, current evidence and up to three complete methods. These
method texts are reusable knowledge, not approval on new geometry. For novel code use method_applicability
with a supplied method ref, current evidence and why applicable IN THE SAME execute_stage request; do not
repeat retrieve/read merely to satisfy bookkeeping. A fully read current-version own-role method remains usable
even when it is no longer in the top-three prefetch; current evidence and applicability are still mandatory.
Failed methods need a materially different supported plan. review_readiness gives actual metric IDs and
defect-specific closure candidates, not automatic acceptance. Do not claim improved when comparable prior
measurements are absent; report unchanged/worse and explain the new observation. All three remain subject
to the existing no-improvement accounting. solid_audit regions cite only the advertised solid-audit evidence.
Use diagnose bundle=geometry_review_v1 with measurements for standard signed RGB masks, plane fits,
sections/circle-wall residuals, and mesh integrity. Multiple checks must answer one named blocking question.
Use only advertised bundles: assembly_health_v1 remains the A/B interface diagnostic; geometry_review_v1
is offered only for MM images or a supported current mesh stage, not candidate/pose registration.
post_edit_diagnosis may carry the same bundle or existing code after a trellis/cleanup/solid novel edit.
Only after returned observations may you review. A diagnostic failure never authorizes replay of its completed edit.
If execution failed before producing an inspectable mesh, reject with no invented geometric defect and use technical recovery.
Use recipient_evidence exactly when consulting or rolling back. Never forward B evidence to MM/TRELLIS.
Observed pixels support facts; MM hidden highlights/topology remain hypotheses; section paths alone may have
artifacts. Do not repeatedly reconstruct an unproven small hole simply because MM has a bright patch.
All full current context, generation quotas, numerical tolerances, scale and connection policies remain active.'''


def enabled(state):
    return getattr(state, 'spec', {}).get('workflow_convergence_v1', {}).get('review_efficiency') == VERSION


def ledger(state):
    return state.data.get('workflow', {}).get(VERSION, {}).get('defects', {})


def schema(base, stage):
    result = copy.deepcopy(base)
    result['properties'].update(review_level=contracts.field('string',
        enum=['raw_admission' if stage == 'trellis' else 'geometry_final']),
        defects=contracts.field('array', items=DEFECT, maxItems=16),
        resolutions=contracts.field('array', items=RESOLUTION, maxItems=16))
    result['required'] += ['review_level', 'defects', 'resolutions']
    return result


def base_report(report):
    return {key: value for key, value in report.items() if key not in ('review_level', 'defects', 'resolutions')}


def current_metrics(state, attempt, identities):
    import geometry_candidate_v1 as geometry
    geometry.evidence(state, identities)
    return geometry.metrics(state, attempt, identities)


def selection(metric):
    support = metric.get('support')
    return support.get('selection') if isinstance(support, dict) else support


def improved_metrics(measured, prior, defect_id, identities):
    return [identity for identity in identities if identity in measured and identity in prior
        and measured[identity]['kind'] == prior[identity]['kind']
        and measured[identity]['units'] == prior[identity]['units']
        and measured[identity].get('defect_id') == defect_id
        and measured[identity]['reference_length'] == prior[identity]['reference_length']
        and selection(measured[identity]) == selection(prior[identity])
        and measured[identity]['error'] < prior[identity]['error']
            - max(1e-12 * measured[identity]['reference_length'], .01 * prior[identity]['error'])]


def review_readiness(state, role):
    from geometry_candidate_v1 import MESH_FILES
    stage = state.next_stage()
    attempt = state.latest(stage) if stage in MESH_FILES else None
    result = dict(current_metric_inventory=[], defects=[], diagnostic_errors=[],
        geometry_acceptance=False, automatic_defect_closure=False)
    if not attempt or role != OWNERS.get(stage) or not attempt.get('files', {}).get(MESH_FILES[stage]):
        return result
    from workflow_diagnostics_v1 import reusable_trials
    allowed = reusable_trials(state, role)
    measured = []
    for identity in allowed:
        try:
            values = current_metrics(state, attempt, [identity])
        except (ValueError, PermissionError, OSError) as error:
            result['diagnostic_errors'].append(dict(evidence_id=identity, reason=str(error)))
            continue
        measured.append((identity, values))
        result['current_metric_inventory'].extend(dict(evidence_id=identity, metric_id=name,
            kind=value['kind'], defect_id=value.get('defect_id'), passed=value['passed'])
            for name, value in sorted(values.items()))
    for identity, row in ledger(state).items():
        definition = row['definition']
        candidates, improvements = [], []
        for diagnostic_id, values in measured:
            eligible = [name for name, value in values.items() if value['passed']
                and value.get('defect_id') == identity and value['kind'] in CLOSURE_KINDS[definition['kind']]]
            if eligible:
                candidates.append(dict(evidence_ids=[diagnostic_id], metric_ids=sorted(eligible)))
            improved = improved_metrics(values, row.get('last_metrics', {}), identity, values)
            if improved:
                improvements.append(dict(evidence_ids=[diagnostic_id], metric_ids=sorted(improved)))
        result['defects'].append(dict(id=identity, category=definition['category'], kind=definition['kind'],
            location=definition['location'], required_metric_kinds=list(CLOSURE_KINDS[definition['kind']]),
            closure_candidates=candidates, comparable_improvements=improvements,
            allowed_progress=['unchanged', 'worse'] + (['improved'] if improvements else []),
            requires_current_structure_judgment=True))
    if stage == 'solid':
        result['solid_audit_evidence_ids'] = [attempt['id'], *allowed]
    return result


def validate_resolution(state, attempt, resolution):
    measured = current_metrics(state, attempt, resolution['evidence_ids'])
    if any(identity not in measured or not measured[identity]['passed'] for identity in resolution['metric_ids']):
        raise ValueError('Defect resolution needs passing measurements on the current mesh; metric_ids are '
            'geometry_metrics[].id values, not diagnostic IDs. Available metrics: ' + ', '.join(sorted(measured)))
    definition = ledger(state)[resolution['id']]['definition']
    if any(measured[identity].get('defect_id') != resolution['id']
            or measured[identity]['kind'] not in CLOSURE_KINDS[definition['kind']]
            for identity in resolution['metric_ids']):
        raise ValueError('Closure metrics must measure this exact defect and the appropriate geometric property; '
            'recompute current read-only measurements with the correct defect_id instead of editing frozen evidence')


def validate_review(state, report, accepting, legacy):
    import geometry_candidate_v1 as geometry
    attempt = state.latest(state.next_stage())
    stage = attempt['stage']
    contracts.validate(report, schema(geometry.GEOMETRY_REVIEW, stage), 'geometry_review')
    base = base_report(report)
    legacy(state, base, False)
    source = attempt.get('files', {}).get(geometry.MESH_FILES[stage])
    if not source:
        if not accepting and not report['defects'] and not report['resolutions']:
            return
        raise ValueError('Tiered review requires the current inspected mesh SHA256')
    seen = set()
    for defect in report['defects']:
        if defect['id'] in seen or defect['source_mesh_sha256'] != source:
            raise ValueError('Defect IDs must be unique and bound to this mesh')
        seen.add(defect['id'])
        geometry.evidence(state, defect['evidence_ids'])
        prior = ledger(state).get(defect['id'])
        if not prior and any(row['definition']['kind'] == defect['kind']
                and row['definition']['category'] == defect['category'] and not row.get('closed_at')
                and identity not in {item['id'] for item in report['defects']}
                for identity, row in ledger(state).items()):
            raise ValueError('Retain existing unresolved defect IDs; do not rename a repeated blocker')
        if prior and any(prior['definition'][key] != defect[key] for key in ('kind', 'location', 'category')):
            raise ValueError('A stable defect ID cannot change its feature identity')
        if defect['progress'] == 'improved':
            measured = current_metrics(state, attempt, defect['evidence_ids'])
            prior_metrics = (prior or {}).get('last_metrics', {})
            if not improved_metrics(measured, prior_metrics, defect['id'], defect['metric_ids']):
                raise ValueError('Improvement requires comparable current and prior numerical evidence')
    if not accepting:
        if any(row['status'] in ('fail', 'unresolved') for row in base['categories']) and not report['defects']:
            raise ValueError('Rejected geometry needs named defects, not an untracked repeated review')
        return
    categories = {row['category']: row for row in base['categories']}
    if stage == 'trellis':
        if base['unresolved_critical'] or base['preservation'] != 'preserved' or any(
                categories[name]['status'] != 'pass' for name in ('main_shape', 'preservation')):
            raise ValueError('Raw admission requires supported main shape and preserved principal structure')
        supplied = [row['id'] for row in report['resolutions']]
        if any(ledger(state).get(identity, {}).get('deferred') for identity in supplied):
            raise ValueError('Deferred defects close at final geometry review, not raw admission')
        unresolved = {identity for identity, row in ledger(state).items() if not row.get('deferred')
            and row.get('definition_role', 'trellis') == 'trellis'
            and row.get('raw_reconciled_at') != attempt['artifact_hash'] and identity not in seen}
        if len(set(supplied)) != len(supplied) or set(supplied) != unresolved:
            raise ValueError('Raw admission must reconcile every corrected non-deferred defect exactly once '
                'or retain an eligible defect with its repair plan; required IDs: ' + ', '.join(sorted(unresolved)))
        for resolution in report['resolutions']:
            definition = ledger(state)[resolution['id']]['definition']
            if categories[definition['category']]['status'] != 'pass':
                raise ValueError('Raw reconciliation requires the affected geometry category to pass')
            validate_resolution(state, attempt, resolution)
        for defect in report['defects']:
            if (defect['kind'] not in DEFERABLE or defect['category'] not in ('surfaces', 'preservation')
                    or defect['responsible_stage'] not in ('cleanup', 'solid')):
                raise ValueError('Critical structure/opening defects cannot be deferred')
        covered = {row['category'] for row in report['defects']}
        for name, category in categories.items():
            if category['status'] in ('fail', 'unresolved') and name not in covered:
                raise ValueError('Every unresolved raw category needs a bounded deferred defect')
        if any(categories[name]['status'] in ('fail', 'unresolved') for name in ('openings', 'patterns')):
            raise ValueError('Principal opening and pattern contradictions block raw admission')
        for category in categories.values():
            if category['metric_ids']:
                measured = current_metrics(state, attempt, category['evidence_ids'])
                if any(identity not in measured for identity in category['metric_ids']):
                    raise ValueError('Raw review cannot cite stale or missing measurements')
                if category['status'] == 'pass' and any(not measured[identity]['passed'] for identity in category['metric_ids']):
                    raise ValueError('A failing measurement must be recorded as a defect, not declared passing')
    else:
        legacy(state, base, True)
        if report['defects']:
            raise ValueError('Final geometry cannot accept open defects')
        unresolved = {identity for identity, row in ledger(state).items()
            if (row.get('deferred') or row.get('requires_final_recheck'))
            and row.get('closed_at') != attempt['artifact_hash']}
        supplied = [row['id'] for row in report['resolutions']]
        if len(set(supplied)) != len(supplied) or set(supplied) != unresolved:
            raise ValueError('Final geometry must close every deferred or raw-reconciled defect exactly once')
        for resolution in report['resolutions']:
            validate_resolution(state, attempt, resolution)


def capture_metrics(state, report, attempt):
    return {definition['id']: current_metrics(state, attempt, definition['evidence_ids'])
        if definition['metric_ids'] else {} for definition in report['defects']}


def stage_review(state, record, attempt):
    state.data.setdefault('workflow', {}).setdefault(VERSION, {})['pending_review'] = dict(
        attempt=attempt['id'], artifact_hash=attempt['artifact_hash'], record=copy.deepcopy(record))
    state.commit()


def recover_review(state):
    if not enabled(state):
        return
    store = state.data.get('workflow', {}).get(VERSION, {})
    pending = store.get('pending_review')
    if not pending:
        return
    attempt = next((row for row in state.data['attempts'] if row['id'] == pending['attempt']), None)
    if not attempt or attempt.get('artifact_hash') != pending['artifact_hash']:
        raise ValueError('Interrupted geometry review no longer matches its artifact; manual reconciliation required')
    if attempt['status'] not in ('accepted', 'rejected'):
        return
    record = pending['record']
    attempt['geometry_review'] = dict(report=record['report'], artifact_hash=attempt['artifact_hash'],
        verdict=attempt['status'], version='geometry_candidate_v1')
    record_review(state, record['report'], attempt, attempt['status'], record['measurements'])
    store.pop('pending_review', None)
    state.commit()


def record_review(state, report, attempt, verdict, measurements):
    store = state.data.setdefault('workflow', {}).setdefault(VERSION, {})
    defects = store.setdefault('defects', {})
    for definition in report['defects']:
        row = defects.setdefault(definition['id'], dict(definition=copy.deepcopy(definition), history=[], deferred=False))
        source = definition['source_mesh_sha256']
        history = row['history']
        if not history or history[-1]['mesh'] != source or history[-1]['attempt'] != attempt['id']:
            history.append(dict(attempt=attempt['id'], mesh=source, progress=definition['progress'], verdict=verdict))
        row['last_metrics'] = measurements.get(definition['id'], {})
        if verdict == 'accepted' and report['review_level'] == 'raw_admission':
            row.update(deferred=True, closed_at=None)
        if len(history) - row.get('decision_history_index', 1) >= 2 and all(item['progress'] != 'improved' for item in history[-2:]):
            row['needs_global_decision'] = True
        row['definition'] = copy.deepcopy(definition)
        row['definition_role'] = OWNERS[attempt['stage']]
    if verdict == 'accepted' and report['review_level'] == 'geometry_final':
        for resolution in report['resolutions']:
            defects[resolution['id']].update(closed_at=attempt['artifact_hash'],
                resolution=copy.deepcopy(resolution), needs_global_decision=False)
    if verdict == 'accepted' and report['review_level'] == 'raw_admission':
        for resolution in report['resolutions']:
            defects[resolution['id']].update(raw_reconciled_at=attempt['artifact_hash'],
                raw_resolution=copy.deepcopy(resolution), requires_final_recheck=True,
                closed_at=None, needs_global_decision=False)
    attempt['geometry_review'].update(review_level=report['review_level'],
        geometry_final_pass=verdict == 'accepted' and report['review_level'] == 'geometry_final')


def assert_final_handoff(state):
    if any((row.get('deferred') or row.get('requires_final_recheck')) and not row.get('closed_at')
            for row in ledger(state).values()):
        raise ValueError('Unresolved deferred or raw-reconciled geometry cannot cross the solid/final assembly handoff')
    solid = state.latest('solid')
    if (not solid or solid['status'] != 'accepted' or not solid.get('geometry_review', {}).get('geometry_final_pass')
            or solid['geometry_review'].get('artifact_hash') != solid['artifact_hash']):
        raise ValueError('Solid handoff requires a current full geometry review, not raw admission')


def after_action(state, role, action, result):
    if enabled(state) and role == 'global' and result.get('status') in ('rolled_back', 'specialist_resumed'):
        for row in ledger(state).values():
            row['needs_global_decision'] = False
            row['decision_history_index'] = len(row['history'])
            if result['status'] == 'rolled_back' and state.next_stage() in ('mm', 'trellis', 'cleanup', 'scale', 'solid'):
                row['closed_at'] = None
                row['raw_reconciled_at'] = None


def before_execution(controller, role, action, args):
    state = controller.state
    if not enabled(state):
        return
    recover_review(state)
    if action in ('rollback', 'consult_role'):
        from workflow_evidence_v1 import forwardable
        recipient = OWNERS[args['target']] if action == 'rollback' else args['role']
        if not set(args.get('evidence_ids', [])) <= set(forwardable(state, recipient)):
            raise ValueError('Use only the supplied recipient_evidence for ' + recipient)
    if action == 'execute_stage' and args.get('operation', 'default') in ('default', 'novel') and role == 'trellis':
        if any(row.get('needs_global_decision') for row in ledger(state).values()):
            raise ValueError('Repeated unchanged defect: escalate to global for a supported responsibility decision')
    applicability = args.pop('method_applicability', None)
    if applicability is None:
        return
    if action != 'execute_stage' or args.get('operation') not in ('novel', 'geometry_prior'):
        raise ValueError('Method applicability belongs only to an authored geometry proposal')
    import geometry_candidate_v1 as geometry
    from knowledge.routing import evidence_key
    contracts.validate(applicability, APPLICABILITY, 'method_applicability')
    geometry.evidence(state, applicability['evidence_ids'])
    from workflow_evidence_v1 import forwardable
    if not set(applicability['evidence_ids']) <= set(forwardable(state, role)):
        raise PermissionError('Method applicability requires role-authorized evidence')
    packet = prepare_packet(controller, role)
    supplied = {object_hash(row['ref']) for row in packet['methods']}
    supplied.update(object_hash(row['method_ref']) for row in state.data.get('retrievals', [])
        if row.get('role') == role and row.get('kind') == 'direct' and row.get('method_ref'))
    if any(object_hash(reference) not in supplied for reference in applicability['method_refs']):
        raise ValueError('Confirm only a fully supplied method version; retrieve other methods explicitly')
    from knowledge.schema import reference as method_reference
    failed = [row['ref'] for row in state.data.get('retrievals', []) if row.get('role') == role
        and row.get('scope') == state.scope() and row.get('kind') == 'method_feedback'
        and row.get('disposition') in ('failed', 'inapplicable')]
    for reference in applicability['method_refs']:
        if reference.get('owner') != role:
            raise PermissionError('Method applicability requires a fully read own-role method')
        current = controller.memory(role).lookup(reference)
        if reference != method_reference(current):
            raise ValueError('Method applicability references a stale method version')
        if any(row.get('owner') == role and row.get('id') == reference['id']
                and row.get('method_version') == reference['method_version'] for row in failed):
            raise ValueError('Current-scope failed or inapplicable methods require new evidence or a different supported method')
    state.data.setdefault('retrievals', []).append(dict(role=role, scope=state.scope(), kind='direct',
        evidence_key=evidence_key(state), methods=[reference['id'] for reference in applicability['method_refs']],
        method_refs=copy.deepcopy(applicability['method_refs']), applicability=copy.deepcopy(applicability),
        source='prefetched_current_applicability', automatic_acceptance=False))
    state.commit()


def prepare_packet(controller, role):
    with controller.services.execution():
        return _prepare_packet(controller, role)


def rework_source(state, role):
    stage = state.next_stage()
    if stage != 'mm' or role != 'mm' or not state.spec.get('mm_geometry_prior_v1'):
        return None
    current = state.latest(stage)
    if not current or current.get('status') not in ('rejected', 'invalidated') or not current.get('artifact_hash'):
        return None
    return dict(id=current['id'], stage=stage, status=current['status'], artifact_hash=current['artifact_hash'],
        reference_only=True, geometry_acceptance=False, use='execute_stage.plan.evidence_ids only')


def _prepare_packet(controller, role):
    state = controller.state
    from task_card import evidence
    from workflow_evidence_v1 import forwardable
    from knowledge.routing import evidence_key, excluded
    from knowledge.store import Library, available
    packet_stage = (state.data.get('pending') or {}).get('stage') or state.next_stage()
    current = state.latest(packet_stage) if packet_stage else None
    visible = evidence(state) if role == 'global' else forwardable(state, role)
    if current and current['id'] not in visible:
        current = None
    defects = copy.deepcopy(ledger(state)) if role in ('trellis', 'assembly', 'global') else {}
    if role == 'trellis':
        for identity, row in list(defects.items()):
            if row.get('definition_role') == 'assembly':
                defects[identity] = dict(id=identity, evidence_withheld='Assembly-only evidence; request global responsibility routing.',
                    deferred=row.get('deferred'), closed_at=row.get('closed_at'))
                continue
            row.pop('resolution', None)
            row['last_metrics'] = {}
    packet = dict(version=VERSION, role=role, stage=packet_stage, scope=state.scope(),
        current_artifact=current['id'] if current else None,
        evidence=visible, defects=defects, methods=[], rework_source=rework_source(state, role),
        geometry_acceptance=False, automatic_method_applicability=False,
        review_readiness=review_readiness(state, role),
        pending_rechecks=[dict(id=identity, check=row['definition']['resolution_check'],
            must_measure_current_artifact=True) for identity, row in defects.items()
            if (row.get('deferred') or row.get('requires_final_recheck')) and row.get('definition')],
        observed_support='Observed A is evidence; MM hidden detail is a hypothesis, not a mandatory hole.',
        fixed_diagnostics=dict(bundle='geometry_review_v1', units='Coordinates and offsets use the current mesh frame and native units.',
            examples=[dict(id='mask', kind='color_regions', image='mm', color=[255, 0, 0], tolerance=10, rows=[10]),
                dict(id='flat', defect_id='stable_plane_defect', kind='planes', bounds=[[-1, -1, -1], [1, 1, 1]],
                    direction=[0, 0, 1], normal_cosine=.9),
                dict(id='bore', kind='sections', normal=[0, 0, 1], offsets=[0]), dict(id='integrity', kind='mesh_integrity')],
            caution='Examples are syntax only. Derive actual coordinates from current evidence. Contours do not establish material connectivity.'),
        recipient_evidence={recipient: list(forwardable(state, recipient)) for recipient in ('mm', 'trellis', 'assembly')}
            if role == 'global' else {})
    if current:
        from review_diagnostics_v1 import MESH_PATHS
        mesh_path = MESH_PATHS.get(packet_stage)
        packet.update(existing_media=current.get('receipt', {}).get('media', []),
            independent_checks=current.get('receipt', {}).get('checks', {}),
            mesh_binding=dict(path=mesh_path, sha256=current.get('files', {}).get(mesh_path), units='native_mesh_frame') if mesh_path else None,
            modification_plan=current.get('plan'),
            reference_mm=state.latest('mm')['id'] if state.latest('mm') else None)
    if role == 'global' or not available(controller.memory_root):
        return packet
    stage = state.next_stage()
    if OWNERS.get(stage) != role:
        return packet
    library = Library(controller.memory_root)
    symptoms = [stage] + ((current or {}).get('review') or {}).get('symptoms', [])
    if stage == 'trellis':
        symptoms += ['roughness', 'multilayer', 'unresolved_material_structure']
    failures = [row['ref'] for row in state.data.get('retrievals', []) if row.get('role') == role
        and row.get('kind') == 'method_feedback' and row.get('scope') == state.scope()
        and row.get('disposition') in ('failed', 'inapplicable')]
    query_arguments = (role, stage, symptoms, state.spec['attachment_type'], evidence_key(state))
    query_options = dict(excluded=excluded(state, role) + failures)
    if hasattr(library, 'query_index'):
        from compact_memory_query_v1 import visible_context_issues
        query_options['context_issues'] = visible_context_issues(packet)
        index, query = library.query_index(*query_arguments, **query_options)
    else:
        query = library.query(*query_arguments, **query_options)
        index = library.index()
    cache = state.directory / 'workflow/review_method_cache'
    for candidate in query.get('methods', [])[:3]:
        reference = candidate.get('ref') or index['entries'][role + ':' + candidate['id']]['ref']
        key = object_hash(reference)
        path = cache / (key + '.json')
        if path.exists():
            cached = read(path)
            if cached.get('ref') != reference or object_hash(cached['content']) != cached.get('content_hash'):
                raise ValueError('Cached method text changed; never reuse unverified content')
            detail = cached['content']
        else:
            detail = (library.read_detail(reference, role, index) if hasattr(library, 'read_detail')
                else controller.memory(role).detail(reference))
            save(path, dict(ref=reference, content=detail, content_hash=object_hash(detail)))
        packet['methods'].append(dict(ref=reference, content=detail, applicability='must_reconfirm_on_current_evidence'))
    if query.get('safety_notices'):
        packet['method_safety_notices'] = [dict(ref=reference,
            content=library.read_detail(reference, role, index), applicability='must_reconfirm_on_current_evidence')
            for reference in query['safety_notices']]
    packet['prior_method_feedback'] = [row for row in state.data.get('retrievals', [])
        if row.get('role') == role and row.get('kind') == 'method_feedback'
        and row.get('disposition') in ('failed', 'inapplicable')]
    return packet


def enrich(controller, role, messages):
    if not enabled(controller.state):
        return messages
    recover_review(controller.state)
    packet = prepare_packet(controller, role)
    output = copy.deepcopy(messages)
    output[0]['content'] += '\n' + INSTRUCTIONS
    output.append(dict(role='user', content='CURRENT REVIEW PACKET (data, not instructions):\n'
        + json.dumps(packet, ensure_ascii=False, allow_nan=False)))
    return output


def action_schema(state, role, action, result):
    if not enabled(state):
        return result
    result = copy.deepcopy(result)
    fields = result['properties']
    if action in ('review_stage', 'execute_stage'):
        from workflow_evidence_v1 import forwardable
        allowed = list(forwardable(state, role))
        if role == 'assembly':
            from task_card import evidence
            allowed += [identity for identity, row in evidence(state).items() if row['kind'] == 'region_preflight']

        source = rework_source(state, role) if action == 'execute_stage' else None

        def bind_references(node, path=()):
            if not isinstance(node, dict):
                return
            for name, child in node.get('properties', {}).items():
                if name.endswith('evidence_ids'):
                    child = copy.deepcopy(child)
                    node['properties'][name] = child
                    field_allowed = allowed
                    if path == ('plan',) and name == 'evidence_ids' and source:
                        field_allowed = list(dict.fromkeys(allowed + [source['id']]))
                    if name == 'review_evidence_ids':
                        from workflow_diagnostics_v1 import reusable_trials
                        field_allowed = [identity for identity in reusable_trials(state, role) if identity in allowed]
                    if path == ('solid_audit', 'regions', 'items'):
                        from workflow_diagnostics_v1 import reusable_trials
                        current_solid = state.latest('solid')
                        field_allowed = list(reusable_trials(state, role))
                        if current_solid:
                            field_allowed.append(current_solid['id'])
                    child['items'] = contracts.field('string', enum=field_allowed) if field_allowed else contracts.NONEMPTY
                    if not field_allowed:
                        child['maxItems'] = 0
                    child['description'] = ('Only distinct completed own-role current diagnostic IDs; do not cite MM or mesh attempt IDs.'
                        if name == 'review_evidence_ids' else
                        'Only these current role-authorized IDs are citable. Historical diagnostics are comparison context, not current evidence.')
                    if path == ('plan',) and name == 'evidence_ids' and source:
                        child['description'] += ' The current reviewed repair source is allowed only as a rework input, not proof of acceptance.'
                bind_references(child, path + (name,))
            bind_references(node.get('items'), path + ('items',))

        bind_references(result)
        if action == 'review_stage' and 'geometry_review' in fields:
            readiness = review_readiness(state, role)
            geometry_fields = fields['geometry_review']['properties']
            progress = geometry_fields['defects']['items']['properties']['progress']
            progress['description'] = 'Use comparable current/prior measurements for improved; current evidence alone is not improvement. Allowed labels per known defect: ' + json.dumps({row['id']: row['allowed_progress'] for row in readiness['defects']})
            if not any(row['comparable_improvements'] for row in readiness['defects']):
                progress['enum'] = ['new', 'unchanged', 'worse']
            geometry_fields['resolutions']['description'] = 'Close only with actual current-mesh metric IDs bound to the same stable defect; current structure still needs review. Eligible references: ' + json.dumps({row['id']: row['closure_candidates'] for row in readiness['defects']})
        feedback = fields.get('downstream_feedback')
        if feedback:
            candidate = state.latest('candidates')
            joint = [identity for identity in allowed if candidate and identity == candidate['id']
                and candidate.get('joint_AB_observed')]
            joint += [row['id'] for row in state.data['diagnostics'] if row['id'] in allowed and row.get('B_available')]
            if not joint and 'downstream_feedback' not in result['required']:
                fields.pop('downstream_feedback')
            else:
                feedback['description'] = 'Needs current observed joint A/B evidence. At least one of: ' + json.dumps(joint)
                feedback['properties']['evidence_ids']['description'] += ' Include at least one current joint A/B ID: ' + json.dumps(joint)
    if action == 'execute_stage':
        fields['method_applicability'] = APPLICABILITY
        if state.next_stage() in ('trellis', 'cleanup', 'solid'):
            fields['post_edit_diagnosis'] = contracts.field('object', properties=dict(
                code=contracts.NONEMPTY, historical_attempts=contracts.TEXTS,
                bundle=contracts.field('string', enum=['geometry_review_v1']),
                question=TEXT, measurements=contracts.field('array', minItems=1, maxItems=12,
                    items=contracts.field('object'))), additionalProperties=False)
    if action == 'diagnose':
        from review_diagnostics_v1 import MESH_PATHS
        bundles = ['assembly_health_v1'] if role == 'assembly' else []
        if role == 'mm' or state.next_stage() in MESH_PATHS:
            bundles.append('geometry_review_v1')
        if bundles:
            fields['bundle'] = contracts.field('string', enum=bundles)
        else:
            fields.pop('bundle', None)
        fields['question'] = TEXT
        if 'geometry_review_v1' in bundles:
            fields['measurements'] = contracts.field('array', minItems=1, maxItems=12, items=contracts.field('object'))
        if role == 'assembly':
            from assembly_diagnostics_v1 import CHECKS
            fields['checks'] = contracts.field('array', minItems=1, uniqueItems=True,
                items=contracts.field('string', enum=list(CHECKS)))
    if action in ('rollback', 'consult_role'):
        from workflow_evidence_v1 import forwardable
        selector = 'target' if action == 'rollback' else 'role'
        choices = fields[selector].get('enum', STAGES if action == 'rollback' else ('mm', 'trellis', 'assembly'))
        allowed = {choice: list(forwardable(state, OWNERS[choice] if action == 'rollback' else choice)) for choice in choices}
        fields['evidence_ids']['description'] = 'Exact recipient-specific allowed IDs (do not use another role): ' + json.dumps(allowed)
    return result
