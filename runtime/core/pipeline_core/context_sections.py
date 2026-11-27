def build_base(controller, role, services):
    state = controller.state
    stage = state.next_stage()
    pending = state.data['pending']
    consultation = state.data.get('consultation')
    if consultation:
        stage = consultation['stage']
    current = state.latest(stage) if stage else None
    from parameter_contract import stage_parameters
    from historical_audit import inventory
    if pending and pending.get('stage') and (not consultation):
        current = state.latest(pending['stage'])
    body = dict(role=role, intent=state.spec['intent'], attachment_type=state.spec['attachment_type'], stage=stage, status=state.data['status'], scope=state.scope(), pending=None if consultation else pending, consultation=consultation, stages={name: None if not state.latest(name) else dict(id=state.latest(name)['id'], status=state.latest(name)['status']) for name in services.base.STAGES}, stage_rubrics=services.base.RUBRICS.get(stage), current_attempt=services.base.compact(current), directive=None if consultation else state.data['directive'], thresholds=dict(radial_mm=0.001, collision_mm3=1e-06), acceptance_profile=state.spec.get('acceptance_profile'), history=state.data['histories'][role][-4:], diagnostics=services.base.compact([row for row in state.data['diagnostics'] if row['owner'] == role][-8:]), generation_authorized=state.spec.get('generation_authorized', False), executor_parameter_contract=stage_parameters(stage), historical_audit_available=inventory(state, role), regression_reuses_upstream_artifacts=bool(state.spec.get('imports')), no_main_session_geometry_takeover=True)
    from .solid_authored import parameter_contract
    body['executor_parameter_contract'] = parameter_contract(state, stage, body['executor_parameter_contract'])
    body['task_card'] = services.base.task_card.snapshot(state, role)
    if state.spec.get('resource_limits'):
        body['resource_limits'] = dict(state.spec['resource_limits'], policy='Frozen unattended-run bounds; stop safely at an action boundary, never relax geometry checks to finish.')
    body['v1_collaboration_enabled'] = services.base.collaboration.enabled(state)
    body['autonomous_tools_v1'] = state.spec.get('autonomous_tools_v1', False)
    body['structure_protection_v1'] = state.spec.get('structure_protection_v1', False)
    body['mm_geometry_prior_v1'] = state.spec.get('mm_geometry_prior_v1', False)
    if role in ('mm', 'global') and state.spec.get('mm_geometry_prior_v1') and state.spec.get('mm_geometry_reasoning_v1'):
        from stability_mm_colors_v1 import capability_contract as reasoning_contract
        body['mm_geometry_reasoning_contract'] = reasoning_contract()
    if role in ('mm', 'global') and state.spec.get('mm_geometry_prior_v1'):
        from mm_geometry_prior import capability_contract
        body['mm_geometry_prior_contract'] = capability_contract()
        source_mm = state.latest('mm')
        body['mm_geometry_prior_source_ready'] = bool(source_mm and source_mm['status'] in ('rejected', 'invalidated') and (source_mm['operation'] != 'geometry_prior'))
    generic = False
    if role in ('assembly', 'global') and state.spec.get('autonomous_tools_v1'):
        from autonomous import capability_contract, uses_generic
        current_root = controller.backend.latest_root('assembly')
        generic = uses_generic(state.spec['attachment_type'], root=current_root)
        body['autonomous_interface_contract'] = capability_contract()
        body['generic_relation_required'] = generic
    if role in ('assembly', 'global') and state.spec.get('structure_protection_v1'):
        from structure_guard import capability_contract
        body['structure_contract'] = capability_contract()
    from interface_access import b_available
    if role == 'global' or b_available(state, role):
        body['collaboration'] = services.base.collaboration.snapshot(state)
        body['region_preflight_feedback'] = [dict(id=row['preflight_id'], revision=row['revision'], model_hash=row['model_hash'], **row['feedback']) for row in services.base.task_card.region_failures(state)[-3:]]
    if role == 'global':
        body['task_card_available_evidence'] = [dict(id=identity, **record) for (identity, record) in list(services.base.task_card.evidence(state).items())[-12:]]
    body['no_progress_guard'] = dict(shared_stalled_actions=state.data['stalled_actions'], escalated=state.data['no_progress_escalated'], consultation_pause_at=state.data.get('no_progress_consultation_limit'), policy='An escalated consultation has one bounded round to return advice and execute a changed step. Cached reads and role switches do not reset or extend it. Provide new verified evidence or pause; no geometry acceptance is implied.')
    forwarded = state.data.get('forwarded_evidence', {}).get(role, [])
    body['forwarded_evidence'] = [dict(id=row['id'], owner=row['owner'], stage=row['stage'], scope=row['scope'], result_hash=row.get('result_hash'), historical_scope=row['scope'] != state.scope(), findings=services.base.compact(row['findings'])) for row in state.data['diagnostics'] if row['id'] in forwarded]
    import_option = controller.backend.import_option(stage) if stage else dict(available=False)
    body['reinspection_option'] = controller.backend.reinspection_option(stage)
    reusable = import_option['available']
    body['reusable_stage_artifact'] = dict(available=reusable, action=dict(action='execute_stage', arguments=dict(stage=stage, operation=import_option['operation'], parameters={})) if reusable else None, restoration_conditions=import_option, behavior='Import frozen upstream output and run independent checks; no generation or GPU use.' if reusable else None)
    if consultation:
        next_action = 'Retrieve own methods as needed, then return_advice; do not mutate artifacts.'
    elif pending:
        next_action = {'handoff': 'approve_handoff', 'region': 'review_region'}.get(pending['kind'], 'Diagnose the evidence; resume_specialist or rollback. No repair handoff exists.')
    elif current and current['status'] == 'awaiting_review':
        next_action = 'review_stage for the current stage and artifact_hash'
    elif stage == 'repair' and (not any((row['status'] == 'approved' for row in state.data['regions']))):
        next_action = 'inspect_B and propose_region grounded in current A evidence, for global review'
    elif stage == 'candidates' and role == 'assembly':
        next_action = 'Inspect A and complete B together; inspect_B is available now. Propose/select supported interfaces, then review_stage before region editing.'
    else:
        next_action = 'execute_stage for ' + str(stage) + '; default is available, subject to checks and rework requirements'
    if generic and role == 'assembly' and (not consultation) and (not pending) and (not (current and current['status'] == 'awaiting_review')) and (stage in ('candidates', 'assembly')):
        next_action = 'Retrieve relevant concepts, diagnose current A/B, then execute_stage operation=novel with sandbox code writing ' + ('candidates.json' if stage == 'candidates' else 'poses.json') + '. No prewritten type-specific solver is required; no fabricated pass fields.'
    body['scheduler_contract'] = dict(handoff_after_stages=['mm', 'solid', 'assembly'], no_handoff_after_stages=['trellis', 'cleanup', 'scale', 'candidates', 'repair'], accepted_repair_next='execute_stage assembly (same specialist, no extra handoff)', next_action=next_action)
    body['memory_search_tags'] = controller.memory(role).tags(stage)
    if role == 'global':
        body['issue_routing'] = services.base.routing.suggestion(controller)
    if role == 'assembly':
        from interface_access import b_available
        body['interface_selection_contract'] = dict(B_available=b_available(state, role), A_only_candidate_gate=False, selection='Joint A/B before candidate acceptance', candidate_freeze='After joint target-identity review and before 3D region/editing', evidence='A support measured independently; B features, proposal context and selection recorded', historical_policy='Old lessons requiring A-only selection before B are superseded; old artifacts keep their original provenance')
    if role == 'mm':
        from mm_prompting import prompt_context
        body['intent'] = 'Complete the occluded part of observed A using visible evidence; choose the generation prompt yourself.'
        body['mm_prompt_context'] = prompt_context()
    media = []
    if current and current.get('receipt'):
        media += current['receipt'].get('media', [])
    if role == 'assembly' and (not consultation):
        for earlier in ('solid', 'candidates'):
            row = state.latest(earlier)
            if row and row['status'] == 'accepted':
                body[earlier + '_evidence'] = services.base.compact(row['receipt'])
                from full_current_context_v1 import ACTIVE
                media += row['receipt'].get('media', []) if ACTIVE.get() else row['receipt'].get('media', [])[-1:]
        if state.latest('solid') and state.latest('solid')['status'] == 'accepted':
            body['editable_base_model_hash'] = controller.backend.model_hash()
        body['regions'] = services.base.compact([services.base.collaboration.public_region(row) for row in state.data['regions'][-3:]])
        from interface_access import b_available
        if b_available(state, role):
            diagnostic = next((row for row in reversed(state.data['diagnostics']) if row['owner'] == role and row['status'] == 'completed' and row.get('B_available') and (row['scope'] == state.scope()) and row['findings'].get('media')), None)
            if diagnostic:
                media += diagnostic['findings']['media']
    if role == 'global' and pending and (pending['kind'] == 'region'):
        region = next((row for row in reversed(state.data['regions']) if row['region_id'] == pending['region_id']))
        body['region_proposal'] = services.base.collaboration.public_region(region)
        media.append(region['image'])
        body['candidate_evidence'] = services.base.compact(state.latest('candidates')['receipt'])
    if role in ('global', 'assembly') and (stage == 'assembly' or (pending or {}).get('stage') == 'assembly'):
        repaired = state.latest('repair')
        if repaired and repaired.get('receipt', {}).get('repair_comparison'):
            body['repair_comparison'] = repaired['receipt']['repair_comparison']
            media.insert(0, body['repair_comparison']['same_camera_comparison'])
    if role == 'mm':
        media = [str(state.directory / 'input_A' / name) for name in ('A_occluded.png', 'occluder_mask.png')] + media
    if not media:
        media = [str(state.directory / 'input_A/A_occluded.png')]
    content = [dict(type='input_text', text=services.base.json.dumps(body, ensure_ascii=False, allow_nan=False))]
    from PIL import Image
    from full_current_context_v1 import ACTIVE
    visible_media = list(dict.fromkeys(media))
    for filename in visible_media if ACTIVE.get() else visible_media[:5]:
        path = services.base.Path(filename).resolve()
        if not path.is_relative_to(state.directory.resolve()) or not path.is_file():
            continue
        picture = Image.open(path).convert('RGB')
        picture.thumbnail((1000, 700))
        buffer = services.base.io.BytesIO()
        picture.save(buffer, format='JPEG', quality=85)
        content.append(dict(type='input_image', image_url='data:image/jpeg;base64,' + services.base.base64.b64encode(buffer.getvalue()).decode()))
    instructions = services.base.INSTRUCTIONS + '\nYOUR ROLE: ' + role
    if role == 'mm':
        from mm_prompting import INSTRUCTIONS as MM_INSTRUCTIONS
        instructions += '\n' + MM_INSTRUCTIONS
    return [dict(role='system', content=instructions), dict(role='user', content=content)]


def add_geometry(controller, role, messages, services):
    binding = controller.state.spec.get(services.geometry.POLICY)
    if binding is not None and binding != services.geometry.policy_binding():
        raise ValueError('Frozen geometry consistency policy changed')
    messages = messages
    if binding is not None:
        messages[0] = dict(messages[0], content=messages[0]['content'] + '\n' + services.geometry.INSTRUCTIONS)
    return messages


def add_stages(controller, role, messages, services):
    messages = messages
    if controller.state.spec.get(services.stages.POLICY) != services.stages.policy_binding():
        raise ValueError('Frozen stage workflow policy changed')
    messages = services.stages.copy.deepcopy(messages)
    body = services.stages.json.loads(messages[1]['content'][0]['text'])
    body['stage_workflow'] = dict(version=services.stages.POLICY, work_package_max_steps=3, package_requires_active_specialist=True, unseen_result_review_forbidden=True)
    if role in ('assembly', 'global'):
        body['stage_workflow'].update(original_first=controller.state.original_route(), repair_requested=bool(controller.state.data.get('repair_requested')), actual_repair_optional=True, original_assembly_preservation='Independent original input binding plus existing rigid/export checks; no performed repair claim')
    messages[0]['content'] += '\n' + services.stages.INSTRUCTIONS
    messages[1]['content'][0]['text'] = services.stages.json.dumps(body, ensure_ascii=False, allow_nan=False)
    return messages


def add_readiness(controller, role, messages, services):
    messages = messages
    if controller.state.spec.get(services.readiness.POLICY) != dict(version=services.readiness.POLICY, instructions_sha256=services.readiness.object_hash(services.readiness.INSTRUCTIONS)):
        raise ValueError('Explicit frozen workflow efficiency policy required')
    if role not in ('global', 'assembly'):
        return messages
    original = messages[1]['content'][0]['text']
    body = services.readiness.json.loads(original)
    body['action_readiness'] = services.readiness.readiness(controller.state, role, body)
    from .assembly_display import active as display_active, POLICY as display_policy
    if display_active(controller.state):
        body['action_readiness'].pop('comparison_fields', None)
        body['action_readiness']['assembly_review_scope'] = display_policy
    from .repair_approval_compatibility import readiness
    readiness(controller.state, body)
    from full_current_context_v1 import enabled
    if enabled(controller.state):
        delivered = services.readiness.copy.deepcopy(messages)
        delivered[1]['content'][0]['text'] = services.readiness.encode(body)
        return delivered
    packed = services.readiness.pack(body)
    if services.readiness.unpack(packed) != body:
        raise ValueError('Lossless snapshot round-trip failed')
    delivered = services.readiness.copy.deepcopy(messages)
    delivered[0]['content'] += '\n' + services.readiness.INSTRUCTIONS
    delivered[1]['content'][0]['text'] = services.readiness.encode(packed)
    if delivered[1]['content'][1:] != messages[1]['content'][1:]:
        raise ValueError('Image inputs must not change')
    transaction = controller.state.data['transactions'][-1]['id'] if controller.state.data['transactions'] else -1
    services.readiness.save(controller.state.directory / 'efficiency_context' / ('%04d_%s.json' % (transaction, role)), dict(role=role, transaction=transaction, original_text_characters=len(original), delivered_text_characters=len(delivered[1]['content'][0]['text']), original_system_characters=len(messages[0]['content']), delivered_system_characters=len(delivered[0]['content']), image_count=len(messages[1]['content']) - 1, images_identical=True, original_fields_preserved=True, lossless_round_trip=True, shared_values=len(packed['shared_values']), original_hash=services.readiness.object_hash(services.readiness.json.loads(original)), enriched_hash=services.readiness.object_hash(body), packed_hash=services.readiness.object_hash(packed)))
    print(services.readiness.encode(dict(event='lossless_context', role=role, transaction=transaction, original_chars=len(original), delivered_chars=len(delivered[1]['content'][0]['text']), images_unchanged=True)), flush=True)
    return delivered


def add_fit(controller, role, messages, services):
    from .assembly_display import active as display_active
    if display_active(controller.state):
        return messages
    if controller.state.spec.get(services.fit.POLICY) != services.fit.policy_binding() or controller.state.spec.get('structure_protection_v1') is not False:
        raise ValueError('Frozen B-guided assembly review policy changed')
    messages = messages
    if role in ('assembly', 'global'):
        messages = services.fit.copy.deepcopy(messages)
        messages[0]['content'] += '\n' + services.fit.INSTRUCTIONS
    return messages


def add_assembly(controller, role, messages, services):
    from .assembly_display import active as display_active
    if display_active(controller.state):
        return messages
    messages = services.assembly.copy.deepcopy(messages)
    if role in ('assembly', 'global'):
        messages[0]['content'] += '\n' + services.assembly.INSTRUCTIONS
    if role == 'assembly' and controller.state.data['status'] == 'active' and services.assembly.b_available(controller.state, role) and (not controller.state.data['pending']) and (not controller.state.data.get('consultation')):
        messages[1]['content'].append(dict(type='text', text=services.assembly.json.dumps(dict(assembly_efficiency=dict(export_retry=controller.backend.export_retry_option(), diagnostic_bundle=dict(name='assembly_health_v1', checks=list(services.assembly.CHECKS), optional=True))))))
    return messages


def add_content(controller, role, messages, services):
    return services.content.normalize_input_content(messages)


def add_uncertainty(controller, role, messages, services):
    if controller.state.spec.get(services.uncertainty.POLICY) != services.uncertainty.policy_binding():
        raise ValueError('Frozen completion uncertainty policy changed')
    messages = services.uncertainty.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.uncertainty.INSTRUCTIONS
    return messages


def add_acceptance(controller, role, messages, services):
    from .assembly_display import active as display_active
    if display_active(controller.state):
        return messages
    if controller.state.spec.get(services.acceptance.POLICY) != services.acceptance.policy_binding():
        raise ValueError('Frozen authored acceptance policy changed')
    messages = services.acceptance.copy.deepcopy(messages)
    if role not in ('assembly', 'global'):
        return messages
    messages[0]['content'] += '\n' + services.acceptance.INSTRUCTIONS
    body = dict(policy=services.acceptance.POLICY, required_for_generic_relations=services.acceptance.contract.required(controller.state), registered=None)
    from .numeric_policy import contract as numeric_contract
    numeric = numeric_contract(controller.state.spec)
    if numeric is not None:
        body['numeric_helper'] = numeric
    store = controller.state.data.get('authored_acceptance', {})
    current_basis = None
    authorized = services.acceptance.b_available(controller.state, 'assembly') or (role == 'global' and controller.state.data['handoffs'].get('trellis') and controller.state.latest('candidates') and (controller.state.latest('candidates')['status'] == 'accepted'))
    if authorized:
        try:
            current_basis = services.acceptance.contract.basis(controller.state)
            body['evidence_token'] = services.acceptance.object_hash(current_basis)
        except ValueError as error:
            body['evidence_token'] = None
            body['registration_blocker'] = str(error)
    if 'workflow_convergence_v1' in controller.state.spec:
        stage = controller.state.next_stage()
        body['registration_stage'] = 'assembly'
        body['registration_available'] = stage == 'assembly' and bool(body.get('evidence_token'))
        if stage != 'assembly':
            body['registration_status'] = 'not_yet_required'
            body['next_step'] = 'First execute and review supported joint candidates, then any approved repair. At assembly the controller issues the token automatically from current accepted evidence. Do not request a token from global or block candidate selection on an absent token.'
        elif not body['registration_available']:
            body['registration_status'] = 'blocked_by_current_evidence'
    if store.get('active') and authorized:
        (record, definition, code) = services.acceptance.contract.method(controller.state, current=False)
        body['registered'] = dict(id=record['id'], definition=definition, code=code, change_reason=record['change_reason'], previous=record['previous'], current_binding=record['basis'] == current_basis)
        if record['previous']:
            (prior, prior_definition, unused) = services.acceptance.contract.method(controller.state, record['previous'], current=False)
            body['registered']['previous_requirements'] = prior_definition['requirements']
        attempt = controller.state.latest('assembly')
        if attempt and attempt.get('acceptance_method_id'):
            root = services.acceptance.contract.root_for(controller.state, attempt)
            services.acceptance.verify(root, attempt['files'])
            report = services.acceptance.read(root / services.acceptance.REPORT)
            body['evaluation'] = {key: value for (key, value) in report.items() if key not in ('basis', 'output_binding', 'repeat_measurements')}
            body['evaluation']['report_sha256'] = services.acceptance.digest(root / services.acceptance.REPORT)
            if attempt.get('status') == 'accepted' and attempt.get('acceptance_method_id') == record['id']:
                try:
                    body['accepted_execution_binding'] = services.acceptance.validate_accepted_basis(controller.state, attempt, record, current_basis)
                    body.update(registration_available=False, registration_status='retained_original_execution', next_step='Use this original executed method_id and report_sha256 for final goal review. Supplemental read-only evidence does not require re-registration or repeated assembly. Global must still assess all required relations and unresolved critical issues.')
                except ValueError as error:
                    body['accepted_execution_binding'] = dict(status='blocked', reason=str(error))
    messages[1]['content'].append(dict(type='input_text', text=services.acceptance.json.dumps(dict(authored_acceptance=body), ensure_ascii=False, allow_nan=False)))
    return messages


def add_delivery(controller, role, messages, services):
    messages = services.delivery.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.delivery.INSTRUCTIONS
    return messages


def add_reuse(controller, role, messages, services):
    from .assembly_display import active as display_active
    if display_active(controller.state):
        return messages
    messages = services.reuse.copy.deepcopy(messages)
    if role in ('assembly', 'global'):
        messages[0]['content'] += '\n' + services.reuse.INSTRUCTIONS
    return messages


def add_shape(controller, role, messages, services):
    from . import pre_solid_guidance
    if controller.state.spec.get(services.shape.POLICY) != services.shape.policy_binding():
        raise ValueError('Frozen TRELLIS shape review policy changed')
    messages = services.shape.copy.deepcopy(messages)
    if role in ('trellis', 'global'):
        messages[0]['content'] += '\n' + services.shape.INSTRUCTIONS
        if pre_solid_guidance.enabled(controller.state.spec):
            messages[0]['content'] += '\n' + pre_solid_guidance.INSTRUCTIONS
            messages[0]['content'] += '\n' + pre_solid_guidance.SURFACE_INSTRUCTIONS
            records = pre_solid_guidance.context(controller.state)
            if records:
                import json
                messages.append(dict(role='user', content='Bound surface correction decisions: ' + json.dumps(records)))
    return messages


def add_methods(controller, role, messages, services):
    messages = services.methods.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.methods.INSTRUCTIONS
    return messages


def add_roundoff(controller, role, messages, services):
    from .assembly_display import active as display_active
    if display_active(controller.state):
        return messages
    if controller.state.spec.get(services.roundoff.POLICY) != services.roundoff.policy_binding():
        raise ValueError('Frozen roundoff review changed')
    messages = services.roundoff.copy.deepcopy(messages)
    if role in ('assembly', 'global'):
        messages[0]['content'] += '\n' + services.roundoff.INSTRUCTIONS
    return messages


def add_execution(controller, role, messages, services):
    if controller.state.spec.get(services.execution.POLICY) != services.execution.policy_binding():
        raise ValueError('Frozen execution reliability policy changed')
    messages = services.execution.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.execution.INSTRUCTIONS
    messages[1]['content'].append(dict(type='input_text', text=services.execution.json.dumps(dict(execution_reliability=dict(stalled_actions=controller.state.data['stalled_actions'], preparation_used=controller.state.data.get('reliability_progress', {}).get('preparation_used', 0), preparation_allowance=6, recovery_actions=controller.state.data.get('reliability_progress', {}).get('recovery_actions', 0), preparation_is_not_experimental_progress=True)))))
    return messages


def add_body(controller, role, messages, services):
    if controller.state.spec.get(services.body.POLICY) != services.body.policy_binding():
        raise ValueError('Frozen body-review policy changed')
    messages = services.body.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.body.INSTRUCTIONS
    from .solid_authored import repair_option
    context = dict(body_review_policy=services.body.policy_binding(),
        geometric_repair_option=repair_option(controller.state, services.body.repair_option(controller.state)))
    if role in ('mm', 'global') and services.body.regularity.enabled(controller.state):
        messages[0]['content'] += '\n' + services.body.regularity.INSTRUCTIONS
        context['mm_regularity_review'] = dict(policy=services.body.regularity.binding(), required_at=['mm.review_stage', 'global.approve_handoff(stage=mm)'], body_assessment_field='regularity_review', schema=services.body.copy.deepcopy(services.body.regularity.SCHEMA))
    if role == 'global':
        context['global_partner_evidence'] = services.body.partner_evidence(controller.state)
        messages[1]['content'].append(services.body.image_message(controller.state.directory / 'body_partner_review/views.jpg'))
    elif role == 'mm':
        context['global_partner_guidance'] = services.body.current_guidance(controller.state)
    messages[1]['content'].append(dict(type='input_text', text=services.body.json.dumps(context, ensure_ascii=False)))
    return messages


def add_repair(controller, role, messages, services):
    if controller.state.spec.get(services.repair.POLICY) != services.repair.policy_binding():
        raise ValueError('Frozen repair tools policy changed')
    messages = services.repair.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.repair.INSTRUCTIONS
    context = {'repair_tools_policy': services.repair.POLICY}
    if role in ('assembly', 'global'):
        context['region_evidence_contract'] = services.repair.region_evidence_v1.context(controller.state)
    messages[1]['content'].append(dict(type='input_text', text=services.repair.json.dumps(context, ensure_ascii=False)))
    return messages


def add_stability(controller, role, messages, services):
    if controller.state.spec.get(services.stability.POLICY) != services.stability.policy_binding():
        raise ValueError('Frozen stability reliability sources changed')
    messages = services.stability.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.stability.INSTRUCTIONS
    if role in ('trellis', 'global'):
        attempt = controller.state.latest('solid')
        if attempt:
            report = controller.backend.root(attempt) / 'mesh_workload.json'
            if report.is_file():
                messages[1]['content'].append(dict(type='input_text', text=services.stability.json.dumps(dict(mesh_workload=services.stability.read(report)), ensure_ascii=False)))
    from .assembly_display import active as display_active
    if role in ('global', 'assembly') and not display_active(controller.state):
        try:
            evidence = services.stability.deferred.current_evidence(controller.state)
            if not evidence['unknown_checks']:
                evidence = dict(available=False, reason='No deferred checks remain')
        except (ValueError, KeyError, FileNotFoundError) as error:
            evidence = dict(available=False, reason=str(error))
        messages[0]['content'] += '\n' + services.stability.DEFERRED_INSTRUCTIONS
        messages[1]['content'].append(dict(type='input_text', text=services.stability.json.dumps(dict(deferred_validation_recovery=evidence), ensure_ascii=False)))
    return services.stability.append_images(messages, controller.state, role)


def add_dependencies(controller, role, messages, services):
    messages = messages
    messages[0]['content'] += '\nThe CPU dependency loading and current-run diagnostic workspace routing have been repaired. Use existing diagnosis and review actions. If solid reinspection is available, reuse preserved geometry rather than generating or voxelizing again. A runtime repair does not accept geometry or overturn any earlier review.'
    return messages


def add_mm(controller, role, messages, services):
    services.mm.verify_binding(controller.state.directory)
    messages = services.mm.copy.deepcopy(messages)
    for message in messages:
        for part in message.get('content', []) if isinstance(message.get('content'), list) else []:
            if part.get('type') != 'input_text':
                continue
            try:
                content = services.mm.json.loads(part['text'])
            except (ValueError, TypeError):
                continue
            services.mm.update_contracts(content)
            part['text'] = services.mm.json.dumps(content, ensure_ascii=False)
    messages[0]['content'] += '\n' + services.mm.INSTRUCTIONS
    if role in ('mm', 'global'):
        rows = services.mm.candidates(controller.backend)
        rows.sort(key=lambda row: bool(row['prediction'].get('checks')), reverse=True)
        rows = rows[:3]
        messages[1]['content'].append(dict(type='input_text', text=services.mm.json.dumps({services.mm.POLICY: dict(candidates=rows, new_cpu_trials=controller.trial_count(), trial_limit=controller.trial_limit(), quality_checks_advisory=True, body_review_required=True)}, ensure_ascii=False)))
        for row in rows:
            attempt = next((item for item in controller.state.data['attempts'] if item['id'] == row['attempt']))
            relative = 'outputs/mm/geometry_prior/proposed.png'
            path = controller.backend.root(attempt) / relative
            if row['candidate_rendered'] and path.is_file() and (not path.is_symlink()) and (path.stat().st_size <= 16 * 1024 * 1024) and (attempt.get('files', {}).get(relative) == services.mm.digest(path)):
                messages[1]['content'].append(dict(type='input_text', text='Historical UNAPPROVED candidate ' + row['attempt'] + '; actual proposed pixels, not the retained original. Reuse requires fresh checks and body review.'))
                messages[1]['content'].append(services.mm.image_message(path))
    return messages


def add_resilience(controller, role, messages, services):
    services.resilience.verify_binding(controller.state.directory)
    messages = services.resilience.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.resilience.INSTRUCTIONS
    (identity, window) = controller.diagnostic_window()
    unified = 'workflow_convergence_v1' in controller.state.spec
    context = dict(diagnostic_window=dict(window, limit=None if unified else 3 + 2 * bool(window['extension']), policy='soft_progress_coordination' if unified else 'legacy_bounded_window'))
    if unified:
        context['diagnostic_window'].update(count=controller.state.data.get('diagnostics_since_review', 0), coordinate_after_fresh_diagnostics=8, preparations_and_technical_failures_excluded=True)
    if role in ('assembly', 'global'):
        failure = services.resilience.acceptance_execution_failure(controller.state.latest('assembly'))
        if failure:
            context['execution_failure'] = failure
    hypothesis = controller.state.data.get(services.resilience.POLICY, {}).get('hypothesis')
    if hypothesis and hypothesis['scope'] == controller.state.scope() and (role in ('global', hypothesis['recipient'])):
        context['geometry_hypothesis'] = hypothesis
    messages[1]['content'].append(dict(type='input_text', text=services.resilience.json.dumps({services.resilience.POLICY: context}, ensure_ascii=False)))
    return messages


def add_transactions(controller, role, messages, services):
    messages = messages
    messages[0]['content'] += '\n' + services.transactions.INSTRUCTIONS
    return messages


def add_memory(controller, role, messages, services):
    messages = services.memory.copy.deepcopy(messages)
    messages[0]['content'] += '\n' + services.memory.INSTRUCTIONS
    return messages


def add_evidence(controller, role, messages, services):
    messages = messages
    messages[0]['content'] += '\n' + services.evidence.INSTRUCTIONS
    evidence = services.evidence.execution_evidence(controller.state, role)
    if evidence:
        messages[1]['content'].append(dict(type='input_text', text=services.evidence.json.dumps(evidence, ensure_ascii=False)))
    return messages
