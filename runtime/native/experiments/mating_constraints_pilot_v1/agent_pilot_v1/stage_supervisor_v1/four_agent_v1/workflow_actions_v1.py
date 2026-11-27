import copy
import json
from dataclasses import dataclass

from common import OWNERS, ROLES, RUBRICS, STAGES
import workflow_contracts_v1 as contracts
from workflow_connection_v1 import EXECUTOR_CHECKS


def field(kind, **values):
    return dict(type=kind, **values)


TEXT = field('string')
OBJECT = field('object')
TEXTS = field('array', items=TEXT)
OBJECTS = field('array', items=OBJECT)
STAGE = field('string', enum=list(STAGES))
OPTIONAL_OBJECT = field(['object', 'null'])
SOLID_AUDIT = field('object', required=['coverage', 'global_integrity', 'regions'], additionalProperties=False,
    properties=dict(coverage=TEXT, global_integrity=TEXT, regions=field('array', minItems=1, maxItems=24,
        items=field('object', required=['id', 'location', 'status', 'evidence_ids', 'resolution_check'],
            additionalProperties=False, properties=dict(id=TEXT, location=TEXT,
                status=field('string', enum=['resolved', 'acceptable_detail', 'confirmed_defect', 'uncertain']),
                evidence_ids=field('array', minItems=1, items=TEXT), resolution_check=TEXT)))))
POST_EDIT_DIAGNOSIS = field('object', required=['code'], additionalProperties=False,
    properties=dict(code=TEXT, historical_attempts=TEXTS))
CONNECTION_PLAN = field('object', required=['relations', 'evidence_ids'], additionalProperties=False,
    properties=dict(evidence_ids=TEXTS, relations=field('array', minItems=1, maxItems=8,
        items=field('object', required=['id', 'description', 'measurements'], additionalProperties=False,
            properties=dict(id=field('string', pattern='^[a-z][a-z0-9_]{0,63}$'), description=TEXT,
                measurements=field('array', maxItems=8, uniqueItems=True,
                    description='Exact custom definition.requirements[].id values, not prose or counterexamples; 1..8 distinct IDs across the plan.',
                    items=field('string', pattern='^[a-z][a-z0-9_]{0,63}$')),
                executor_checks=field('array', uniqueItems=True, items=field('string', enum=list(EXECUTOR_CHECKS)),
                    description='Existing independent platform checks, never declarations of success.'))))))


@dataclass(frozen=True)
class Action:
    roles: tuple
    required: tuple
    properties: dict
    description: str


SPECIALISTS = tuple(role for role in ROLES if role != 'global')
REGISTRY = {
    'retrieve_methods': Action(tuple(ROLES), (), dict(symptoms=TEXTS, offset=field('integer', minimum=0),
        conceptual=field('boolean')), 'Search own current methods; direct supplied references should be read instead.'),
    'read_method': Action(tuple(ROLES), (), dict(id=TEXT, ref=OBJECT, case_offset=field('integer', minimum=0)),
        'Read one own-role method by id OR owner/id reference. No historical cases are required.'),
    'lookup_issue': Action(('global',), (), dict(symptoms=TEXTS, observed_stage=STAGE),
        'Route a supported issue to candidate owners; this does not establish its cause.'),
    'cross_role_index': Action(('global',), (), {}, 'Read routing metadata only, not other roles\' method bodies.'),
    'read_context': Action(tuple(ROLES), ('id', 'content_hash'), dict(id=TEXT, content_hash=TEXT),
        'Read an explicitly advertised current-role detail; stale hashes require a fresh snapshot.'),
    'inspect_provenance': Action(SPECIALISTS, (), dict(stages=field('array', items=STAGE)),
        'Inspect own-stage artifact provenance only; consult the owner for other stages.'),
    'read_diagnostic': Action(SPECIALISTS, ('identity',), dict(identity=TEXT, include_code=field('boolean'),
        pointer=field('string'), offset=field('integer', minimum=0), limit=field('integer', minimum=1, maximum=48)),
        'Read own preserved diagnostic findings and optionally its program.'),
    'execute_stage': Action(SPECIALISTS, ('stage',), dict(stage=STAGE, operation=TEXT, parameters=OBJECT,
        plan=OPTIONAL_OBJECT, code=field(['string', 'null']), reuse_diagnostics=TEXTS,
        geometry_hypothesis=OBJECT, post_edit_diagnosis=POST_EDIT_DIAGNOSIS),
        'Execute current owned stage; default, novel, geometry_prior, approved and register_acceptance retain their contracts.'),
    'execute_known': Action(SPECIALISTS, ('id',), dict(id=TEXT, parameters=OBJECT, plan=OPTIONAL_OBJECT),
        'Execute an applicable own-role method; conceptual/warning records are not executable.'),
    'work_bundle': Action(SPECIALISTS, ('template',), dict(template=field('string',
        enum=['prepare_stage', 'inspect_pair', 'register_and_execute', 'approved_repair']),
        method_refs=OBJECTS, diagnosis=OBJECT, registration=OBJECT, execution=OBJECT),
        'Fixed same-role mechanical bundle. Never includes review of unseen results; stops at any error or role boundary.'),
    'review_stage': Action(SPECIALISTS, ('stage', 'token', 'verdicts', 'reason', 'symptoms'),
        dict(stage=STAGE, token=TEXT, verdicts=OBJECT, reason=TEXT, symptoms=TEXTS,
            downstream_feedback=OBJECT, repair_assessment=OBJECT, comparison=OBJECT,
            connection_plan=CONNECTION_PLAN, review_evidence_ids=TEXTS, solid_audit=SOLID_AUDIT),
        'Review actual images and all rubric keys. Accepting joint candidates requires a supported connection_plan in this same review.'),
    'diagnose': Action(SPECIALISTS, (), dict(code=TEXT, reuse_diagnostics=TEXTS, historical_attempts=TEXTS,
        bundle=field('string', enum=['assembly_health_v1']), checks=TEXTS),
        'Read-only numeric sandbox; output /work/diagnosis.json. Never edit the input meshes.'),
    'inspect_B': Action(('assembly',), (), {}, 'Inspect complete B only after its existing access gate opens.'),
    'render_views': Action(('trellis', 'assembly'), ('stages', 'views'), dict(
        stages=field('array', minItems=1, maxItems=3, uniqueItems=True,
            items=field('string', enum=['trellis', 'cleanup', 'solid', 'repair'])),
        views=field('array', minItems=1, maxItems=4, uniqueItems=True,
            items=field('string', enum=['front', 'back', 'side', 'opposite_side', 'top', 'bottom', 'oblique']))),
        'Read-only shared-camera A mesh views and silhouettes. No edits, no B/GT reading, no geometry acceptance.'),
    'reinspect_stage': Action(SPECIALISTS, ('stage', 'plan'), dict(stage=STAGE, plan=contracts.REWORK_PLAN),
        'Retry only the bound resource-failed independent inspector of completed generation. '
        'No regeneration or edits; the prior unreviewed failure stays intact and the new receipt still needs review.'),
    'propose_region': Action(('assembly',), ('proposal',), dict(proposal=OBJECT),
        'Propose current-evidence region and repair_plan together; not permission to edit yet.'),
    'review_region': Action(('global',), ('region_id', 'accepted', 'reason'),
        dict(region_id=TEXT, accepted=field('boolean'), reason=TEXT, plan_checks=OBJECT),
        'Existing combined plan/region approval. Current geometry binding and plan checks are mandatory.'),
    'approve_handoff': Action(('global',), ('accepted', 'reason'),
        dict(accepted=field('boolean'), reason=TEXT, version_choice=TEXT, acceptance_review=OBJECT),
        'Existing MM, solid or final assembly handoff only; numerical failure cannot be approved away.'),
    'escalate': Action(SPECIALISTS, ('reason', 'target_stage', 'suggested_action'),
        dict(reason=TEXT, target_stage=STAGE, suggested_action=TEXT, symptoms=TEXTS,
            evidence_ids=TEXTS, downstream_feedback=OBJECT,
            local_repair_status=field('string', enum=['available', 'exhausted', 'uncertain', 'not_applicable'])),
        'Route a supported blocker to global; mark local_repair_status exhausted when this stage cannot repair it.'),
    'rollback': Action(('global',), ('target', 'reason', 'directive'),
        dict(target=STAGE, reason=TEXT, directive=TEXT, evidence_ids=TEXTS),
        'Route to a justified upstream/repair stage using current evidence; never reset resource usage.'),
    'resume_specialist': Action(('global',), ('directive',), dict(directive=TEXT, evidence_ids=TEXTS,
        diagnostic_extension=OBJECT, geometry_hypothesis=OBJECT, route=TEXT),
        'Resume with a concrete changed next step; an exhausted program route needs a different supported route.'),
    'consult_role': Action(('global',), ('role', 'symptoms', 'evidence_ids'),
        dict(role=field('string', enum=list(SPECIALISTS)), symptoms=TEXTS, evidence_ids=TEXTS,
            method_refs=OBJECTS, target_stage=STAGE), 'Consult one specialist with explicit authorized evidence and method references.'),
    'return_advice': Action(SPECIALISTS, ('advice', 'evidence_ids'), dict(advice=TEXT, evidence_ids=TEXTS),
        'Return bounded read-only advice; no artifact approval or edits.'),
    'restore_version': Action(('global',), ('version_id', 'reason', 'directive'),
        dict(version_id=TEXT, reason=TEXT, directive=TEXT), 'Offer a retained version for fresh approved restoration and inspection.'),
    'update_task_card': Action(('global',), (), dict(expected_revision=field('integer'), confirmed=OBJECTS,
        uncertain=OBJECTS, obstacle=field(['string', 'null']), next_step=OBJECT, evidence_ids=TEXTS),
        'Optional advisory card; invalid bookkeeping does not invalidate a legal primary action.'),
    'remember_experience': Action(tuple(ROLES), ('evidence_ids',), dict(description=TEXT,
        conditions=field(['string', 'object', 'array']), exclusions=field(['string', 'object', 'array']),
        tags=TEXTS, evidence_ids=TEXTS, issue_codes=TEXTS, record_kind=TEXT, links=OBJECTS,
        method_ref=OBJECT, stages=field('array', items=STAGE), procedure=TEXT, operation=TEXT,
        applicability=OBJECT),
        'Update an explicitly referenced current method or add a distinct method; never publish fabricated validation.'),
    'pause_task': Action(tuple(ROLES), ('reason',), dict(reason=TEXT, resume_plan=OBJECT),
        'Report unsupported capability, or offer a different evidence-supported route to continue this same case.'),
}
CARD_ACTIONS = {'approve_handoff', 'review_region', 'resume_specialist', 'consult_role', 'pause_task'}
FEEDBACK_ACTIONS = {'read_method', 'return_advice', 'review_stage', 'escalate', 'remember_experience', 'pause_task'}
ADVISORY = {'retrieve_methods', 'read_method', 'inspect_provenance', 'read_diagnostic', 'return_advice', 'read_context'}


def properties(action):
    result = copy.deepcopy(REGISTRY[action].properties)
    if action in CARD_ACTIONS:
        result['task_card'] = copy.deepcopy(contracts.TASK_CARD)
    if action in FEEDBACK_ACTIONS:
        result['method_feedback'] = copy.deepcopy(contracts.METHOD_FEEDBACK)
    if action in ('review_stage', 'approve_handoff'):
        result['body_assessment'] = copy.deepcopy(contracts.BODY_ASSESSMENT)
    if action == 'approve_handoff':
        result['partner_review'] = copy.deepcopy(contracts.PARTNER_REVIEW)
    if action in ('rollback', 'resume_specialist', 'consult_role'):
        result['b_guidance'] = copy.deepcopy(contracts.PARTNER_REVIEW)
    if action == 'resume_specialist':
        result['mm_retry_extension'] = copy.deepcopy(contracts.RETRY_EXTENSION)
    if action == 'return_advice':
        result['deferred_validation'] = copy.deepcopy(contracts.DEFERRED_VALIDATION)
    if action == 'pause_task':
        result['repair_disposition'] = copy.deepcopy(contracts.REPAIR_DISPOSITION)
    for name in ('downstream_feedback', 'repair_assessment', 'comparison', 'acceptance_review',
            'plan_checks', 'diagnostic_extension', 'geometry_hypothesis', 'resume_plan'):
        if name in result:
            result[name] = copy.deepcopy(getattr(contracts, name.upper()))
    if 'plan' in result:
        result['plan'] = copy.deepcopy(contracts.REWORK_PLAN)
    return result


def available(state, role):
    if role != state.role() or state.data.get('status', 'active') != 'active':
        return []
    names = [name for name, definition in REGISTRY.items() if role in definition.roles]
    if state.data.get('consultation'):
        return [name for name in names if name in ADVISORY]
    if role != 'global':
        names.remove('return_advice')
    pending = state.data.get('pending') or {}
    stage = state.next_stage()
    current = state.latest(stage) if stage and hasattr(state, 'latest') else None
    if 'reinspect_stage' in names:
        from workflow_inspection_v1 import option
        if not option(state, stage)['available']:
            names.remove('reinspect_stage')
    if role == 'global':
        if pending.get('kind') != 'handoff':
            names.remove('approve_handoff')
        if pending.get('kind') != 'region':
            names.remove('review_region')
        if not pending or pending.get('kind') in ('handoff', 'region'):
            names.remove('resume_specialist')
    else:
        from workflow_diagnostics_v1 import rereview_option
        if (not current or current.get('status') != 'awaiting_review') and not rereview_option(state, role)['available']:
            names.remove('review_stage')
        elif current and current.get('status') == 'awaiting_review':
            names = [name for name in names if name not in ('execute_stage', 'execute_known', 'work_bundle', 'propose_region')]
    if role == 'assembly':
        from interface_access import b_available
        if not b_available(state, role):
            names = [name for name in names if name not in ('inspect_B', 'propose_region')]
        if state.next_stage() != 'repair':
            names = [name for name in names if name != 'propose_region']
    from workflow_rollback_v1 import filter_actions
    from technical_diagnostics_v1 import filter_actions as technical_filter
    return technical_filter(state, role, filter_actions(state, role, names))


def schema(state, role, action):
    definition = REGISTRY[action]
    result = dict(type='object', properties=properties(action), required=list(definition.required),
        additionalProperties=False)
    fields, required = result['properties'], result['required']
    if action == 'resume_specialist':
        fields['diagnosis_only'] = field('boolean',
            description='True grants technical read-only recovery, or evidence-only follow-up of an accepted final assembly; never a geometry retry. Final follow-up preserves the pose and returns to global review after a completed diagnostic.')
        from original_assembly_v1 import repair_entry_available
        if repair_entry_available(state):
            fields['target_stage'] = field('string', enum=['repair'], description=
                'Explicitly enter the existing bounded local-repair proposal/region approval lifecycle. '
                'Preserves accepted upstream and candidates; does not authorize editing. '
                'Use this for supported local geometry adaptation: route alone is only a label and does not change stage.')
    import geometry_candidate_v1
    geometry_candidate_v1.schema(state, action, fields)
    if 'geometry_review' in fields:
        required.append('geometry_review')
    stage = state.next_stage()
    pending = state.data.get('pending') or {}
    if action == 'inspect_provenance':
        fields['stages'] = field('array', items=field('string', enum=[name for name, owner in OWNERS.items() if owner == role]))
    if action in ('rollback', 'resume_specialist', 'consult_role'):
        from workflow_evidence_v1 import forwardable
        recipients = SPECIALISTS if action == 'consult_role' else (
            [OWNERS[stage]] if action == 'resume_specialist' and stage else SPECIALISTS)
        allowed = sorted({identity for recipient in recipients for identity in forwardable(state, recipient)})
        fields['evidence_ids'] = field('array', maxItems=5, uniqueItems=True, items=field('string', enum=allowed))
        if role == 'global':
            from workflow_rollback_v1 import option
            recovery = option(state)
            if recovery['required']:
                if action == 'rollback':
                    fields['target'] = field('string', enum=[row['stage'] for row in recovery['targets']])
                if action == 'consult_role':
                    fields['target_stage'] = field('string', enum=STAGES[:STAGES.index(recovery['source_stage'])])
                    if 'target_stage' not in required:
                        required.append('target_stage')
    if action in ('execute_stage', 'review_stage', 'reinspect_stage') and stage:
        fields['stage'] = field('string', enum=[stage])
    if action == 'propose_region':
        fields['proposal'] = copy.deepcopy(contracts.REGION)
        if state.spec.get('structure_protection_v1'):
            plan = fields['proposal']['properties']['repair_plan']
            plan['properties']['structure_contract'] = OBJECT
            plan['required'].append('structure_contract')
    if action == 'escalate' and (role != 'assembly' or stage != 'candidates'):
        fields.pop('downstream_feedback', None)
    if action == 'execute_stage' and stage != 'assembly':
        fields['operation'] = field('string', enum=['default', 'novel', 'known', 'import', 'reinspect',
            'restore', 'geometry_prior', 'approved', 'work_package'])
        fields['operation']['description'] = ('Acceptance registration is not needed or available before accepted '
            'candidates and any necessary approved repair. A missing evidence_token here is expected, not a controller failure.')
    if action == 'execute_stage' and stage != 'solid':
        fields.pop('post_edit_diagnosis', None)
    if action in ('diagnose', 'execute_stage'):
        from workflow_diagnostics_v1 import reusable_trials
        eligible = reusable_trials(state, role)
        fields['reuse_diagnostics'] = field('array', maxItems=8 if eligible else 0, uniqueItems=True,
            items=field('string', enum=eligible) if eligible else TEXT,
            description='Current-geometry results only. For older geometry read_diagnostic(include_code=true), '
                'adapt the program and measure the new mesh; historical_attempts is comparison only.')
    if action == 'render_views':
        stages = ['trellis', 'cleanup', 'solid'] + (['repair'] if role == 'assembly' else [])
        fields['stages']['items']['enum'] = stages
    if action == 'review_stage':
        fields['verdicts'] = contracts.closed({key: field('boolean') for key in RUBRICS.get(stage, [])})
        if stage == 'solid':
            from workflow_diagnostics_v1 import rereview_option, solid_audit_required, reusable_trials
            option = rereview_option(state, role)
            eligible = reusable_trials(state, role)
            fields['review_evidence_ids'] = field('array', minItems=1, maxItems=8, uniqueItems=True,
                items=field('string', enum=eligible) if eligible else TEXT)
            if option['available']:
                required.extend(['review_evidence_ids', 'solid_audit'])
            elif solid_audit_required(state):
                required.append('solid_audit')
        else:
            fields.pop('review_evidence_ids', None)
            fields.pop('solid_audit', None)
        if stage in contracts.BODY_STAGES:
            required.append('body_assessment')
            if stage == 'mm':
                fields['body_assessment']['properties']['repair_action']['enum'].remove('mesh_geometry')
            else:
                fields['body_assessment']['properties']['repair_action']['enum'].remove('mm_geometry_prior')
        else:
            fields.pop('body_assessment', None)
        for name, owner_stage in [('downstream_feedback', 'candidates'), ('connection_plan', 'candidates'),
                ('repair_assessment', 'repair'), ('comparison', 'assembly')]:
            if stage != owner_stage:
                fields.pop(name, None)
            elif name != 'connection_plan' and hasattr(state, 'latest'):
                current = state.latest(stage) or {}
                if current.get('receipt', {}).get('hard_pass') is True:
                    required.append(name)
    if action == 'approve_handoff':
        if pending.get('stage') in ('mm', 'solid'):
            required.extend(['body_assessment', 'partner_review'])
            fields.pop('acceptance_review', None)
            incompatible = 'mesh_geometry' if pending['stage'] == 'mm' else 'mm_geometry_prior'
            fields['body_assessment']['properties']['repair_action']['enum'].remove(incompatible)
        else:
            fields.pop('body_assessment', None)
            fields.pop('partner_review', None)
            fields['version_choice'] = field('string', enum=['prefer_current', 'retain_preferred',
                'retain_alternative', 'reject', 'keep_previous'])
            if pending.get('stage') == 'assembly':
                required.append('version_choice')
    import mm_regularity_review_v1
    mm_regularity_review_v1.extend_schema(state, role, action, fields)
    if role != 'global':
        for name in ('task_card', 'resume_plan', 'repair_disposition'):
            fields.pop(name, None)
    if role == 'mm':
        fields.pop('geometry_hypothesis', None)
    if role != 'assembly':
        fields.pop('deferred_validation', None)
    if action == 'consult_role':
        fields['symptoms'] = field('array', minItems=1,
            items=field('string', pattern='[a-z][a-z_0-9]{0,59}'))
    if action == 'resume_specialist' and stage != 'mm':
        fields.pop('mm_retry_extension', None)
    if action == 'work_bundle':
        templates = ['prepare_stage']
        if role == 'assembly':
            templates.append('inspect_pair')
            if stage == 'assembly':
                templates.append('register_and_execute')
            if stage == 'repair':
                templates.append('approved_repair')
        fields['template']['enum'] = templates
        if role == 'assembly':
            fields['diagnosis'] = schema(state, role, 'diagnose')
            if stage == 'assembly':
                for name, operations in [('registration', ['register_acceptance']), ('execution', ['default', 'novel'])]:
                    fields[name] = schema(state, role, 'execute_stage')
                    fields[name]['properties']['operation'] = field('string', enum=operations)
                    fields[name]['required'].append('operation')
    import review_efficiency_v1 as efficiency
    result = efficiency.action_schema(state, role, action, result)
    from scale_calibration_v1 import action_schema as calibration_schema
    result = calibration_schema(state, role, action, result)
    import workflow_bounded_recovery_v1 as bounded
    bounded.schema(state, role, action, result)
    return result


def tools(state, role):
    result = []
    for name in available(state, role):
        definition = REGISTRY[name]
        result.append(dict(type='function', name='act_' + role + '__' + name,
            description=definition.description, parameters=schema(state, role, name), strict=False))
    return result


def validate_value(value, schema, path):
    contracts.validate(value, schema, path)


def validate(state, role, action, arguments):
    if action not in available(state, role):
        raise PermissionError('Action is not available in the current role/state: %s; available=%s' %
            (action, ', '.join(available(state, role))))
    if not isinstance(arguments, dict):
        raise contracts.ContractError(action, 'arguments must be a structured object')
    if action in ('execute_stage', 'review_stage', 'reinspect_stage') and OWNERS.get(arguments.get('stage')) != role:
        raise PermissionError('Stage is not owned by this role')
    contract = schema(state, role, action)
    if 'task_card' in contract['properties']:
        contract['properties']['task_card'] = {}
    contracts.validate(arguments, contract, action)
    if action == 'propose_region':
        proposal = arguments['proposal']
        execution = proposal['repair_plan']['execution']
        for name in ('preserve', 'validation'):
            entries = [value.strip() for value in proposal['repair_plan'][name]]
            if len(entries) != len(set(entries)):
                raise contracts.ContractError('propose_region.proposal.repair_plan.' + name,
                    'entries must be distinct after trimming whitespace', contracts.PLAN_ITEMS)
        contracts.validate(execution, contracts.REPAIR_EXECUTIONS[execution['operation']],
            'propose_region.proposal.repair_plan.execution')
        for index, volume in enumerate(proposal['volumes']):
            contracts.validate(volume, contracts.BOX if volume['type'] == 'box' else contracts.SPHERE,
                'propose_region.proposal.volumes[%d]' % index)
            if volume['type'] == 'box' and any(lower >= upper for lower, upper in zip(*volume['bounds_mm'])):
                raise contracts.ContractError('propose_region.proposal.volumes[%d].bounds_mm' % index,
                    'box upper bounds must exceed lower bounds on every axis', contracts.BOX['properties']['bounds_mm'])
    if action == 'reinspect_stage' and arguments['plan'] is None:
        raise contracts.ContractError('reinspect_stage.plan', 'Explain the bound inspection failure and cite its attempt', contracts.REWORK_PLAN)
    if action in ('rollback', 'resume_specialist', 'consult_role'):
        from workflow_evidence_v1 import forwardable
        recipient = (arguments.get('role') if action == 'consult_role' else OWNERS.get(
            arguments.get('target') if action == 'rollback' else state.next_stage()))
        allowed = forwardable(state, recipient)
        if not set(arguments.get('evidence_ids', [])) <= set(allowed):
            raise contracts.ContractError(action + '.evidence_ids',
                'Use current authorized diagnostics or artifacts for ' + str(recipient),
                field('array', items=field('string', enum=list(allowed))))
    if action == 'read_method' and (('id' in arguments) == ('ref' in arguments)):
        raise ValueError('Read a method by id OR ref, not both')
    if action == 'execute_stage' and OWNERS[arguments['stage']] != role:
        raise PermissionError('Stage is not owned by this role')
    if action == 'diagnose' and (('code' in arguments) == ('bundle' in arguments)):
        raise ValueError('Provide a diagnostic code OR a supported bundle')
    if action in ('review_stage', 'approve_handoff'):
        assessment = arguments.get('body_assessment', {})
        import mm_regularity_review_v1
        review_stage = (state.data.get('pending') or {}).get('stage') if action == 'approve_handoff' else arguments.get('stage')
        if review_stage == 'mm' and mm_regularity_review_v1.enabled(state):
            mm_regularity_review_v1.validate(assessment, arguments.get('accepted') is True
                if action == 'approve_handoff' else all(arguments['verdicts'].values()))
        if assessment.get('repair_action') == 'targeted_regeneration' and not assessment.get('repair_reason'):
            raise contracts.ContractError(action + '.body_assessment.repair_reason',
                'required when choosing targeted_regeneration', contracts.EVIDENCE)
        accepting = arguments.get('accepted') is True if action == 'approve_handoff' else all(arguments['verdicts'].values())
        if assessment.get('classification') in ('main_shape_defect', 'unresolved'):
            if accepting:
                raise contracts.ContractError(action + '.body_assessment.classification',
                    'A main-body defect cannot accompany passing verdicts. Reject the current body and route repair; '
                    'do not relabel a defect merely to proceed.', contracts.BODY_ASSESSMENT)
            if assessment.get('repair_action') == 'none':
                raise contracts.ContractError(action + '.body_assessment.repair_action',
                    'A body defect requires a supported diagnostic or repair direction.', contracts.BODY_ASSESSMENT)
    if action == 'work_bundle':
        from types import SimpleNamespace
        from workflow_bundles_v1 import steps
        try:
            scheduled = steps(SimpleNamespace(state=state), role, arguments)
        except (ValueError, PermissionError) as error:
            raise contracts.ContractError(action, str(error), schema(state, role, action)) from error
        for name, value in scheduled:
            validate(state, role, name, value)
    return copy.deepcopy(arguments)


def parse(response, state, role, legacy=False):
    calls = [row for row in response.get('output', []) if row.get('type') == 'function_call']
    if len(calls) != 1:
        raise ValueError('Return exactly one structured tool call')
    call = calls[0]
    prefix = 'act_' + role + '__'
    if call.get('name', '').startswith(prefix):
        action = call['name'][len(prefix):]
        arguments = call.get('arguments', {})
        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    elif legacy and call.get('name') == 'act_' + role:
        from decision import parse_decision
        action, arguments = parse_decision(response, role, available(state, role))
    else:
        raise PermissionError('Wrong role or legacy tool name')
    try:
        return action, validate(state, role, action, arguments)
    except (ValueError, TypeError, KeyError, PermissionError) as error:
        error.action = action
        raise
