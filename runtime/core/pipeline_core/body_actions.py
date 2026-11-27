def execute(self, role, action, args, services):
    state = self.state
    if state.spec.get(services.body.POLICY) != services.body.policy_binding():
        raise ValueError('Frozen body-review policy changed')
    if role != state.role() or state.data['status'] != 'active':
        raise PermissionError('Only the scheduled active role can act')
    if 'task_card' in args or 'method_feedback' in args:
        return self.dispatch_leaf(role, action, args)
    if action == 'execute_stage' and args.get('operation') == 'work_package':
        import stage_work_package_v1
        return stage_work_package_v1.execute(self, role, args, self.execute)
    from . import pre_solid_guidance
    surface = pre_solid_guidance.validate(state, role, action, args)
    arguments = services.body.copy.deepcopy(args)
    if surface is not None:
        arguments.pop(pre_solid_guidance.FIELD)
    stage = arguments.get('stage', (state.data.get('pending') or {}).get('stage'))
    body = None
    partner = None
    guidance = None
    if action == 'review_stage' and stage in services.body.BODY_STAGES:
        body = services.body.assessment(arguments.pop('body_assessment', None), stage, all(arguments.get('verdicts', {}).values()), regularity_required=stage == 'mm' and services.body.regularity.enabled(state))
    if action == 'approve_handoff' and stage in ('mm', 'solid'):
        body = services.body.assessment(arguments.pop('body_assessment', None), stage, arguments.get('accepted') is True, regularity_required=stage == 'mm' and services.body.regularity.enabled(state))
        partner = services.body.partner_review(state, arguments.pop('partner_review', None))
    if 'b_guidance' in arguments:
        target = arguments.get('target') if action == 'rollback' else arguments.get('role') if action == 'consult_role' else 'mm'
        if role != 'global' or action not in ('rollback', 'resume_specialist', 'consult_role') or target != 'mm':
            raise PermissionError('Only global can direct explicit B guidance to MM')
        if action == 'resume_specialist' and state.next_stage() != 'mm':
            raise PermissionError('B guidance resumption must target MM')
        source = state.latest('mm')
        if not source or not source.get('artifact_hash') or source['status'] not in ('accepted', 'rejected', 'invalidated'):
            raise ValueError('Guidance requires an actual reviewed MM source')
        guidance = dict(services.body.partner_review(state, arguments.pop('b_guidance')), source_attempt=source['id'], source_hash=source['artifact_hash'], author='global', interpretation_is_not_GT=True, raw_B_forwarded=False)
    disposition = arguments.pop('repair_disposition', None)
    if disposition is not None and (action != 'pause_task' or role != 'global'):
        raise PermissionError('Repair disposition belongs to the existing global stop decision')
    from .solid_authored import repair_option
    from .solid_repair_evidence import before_review
    before_review(state, role, action, arguments)
    option = repair_option(state, services.body.repair_option(state))
    if action == 'pause_task' and role == 'global' and option:
        if not isinstance(disposition, dict) or set(disposition) != {'attempted', 'reason'} or type(disposition['attempted']) is not bool:
            raise ValueError('Before a geometric stop, explain attempted repair or the specific repair blocker')
        disposition = dict(attempted=disposition['attempted'], reason=services.body.compact_text(disposition['reason'], 'repair disposition'))
        current = state.latest(option['stage'])
        if disposition['attempted'] and (not any((row['stage'] == option['stage'] and row.get('dependencies') == current.get('dependencies') and (row['operation'] in ('novel', 'known', 'geometry_prior')) for row in state.data['attempts']))):
            raise ValueError('No executed geometric repair supports attempted=true')
    prior_guidance = services.body.current_guidance(state) if role == 'mm' and action == 'execute_stage' else None
    result = self.dispatch_leaf(role, action, arguments)
    if surface is not None:
        pre_solid_guidance.record(state, stage, surface, all(arguments.get('verdicts', {}).values()))
        result['surface_correction'] = services.body.copy.deepcopy(state.latest(stage)[pre_solid_guidance.FIELD])
    if body is not None:
        attempt = state.latest(stage)
        if action == 'review_stage':
            attempt['body_assessment'] = body
            result['geometric_repair_option'] = repair_option(state, services.body.repair_option(state))
        else:
            state.data.setdefault('body_handoff_reviews', []).append(dict(attempt=attempt['id'], artifact_hash=attempt['artifact_hash'], assessment=body, partner_review=partner, accepted=arguments['accepted']))
    if guidance is not None:
        state.data['global_partner_guidance'] = guidance
        result['B_informed_MM_guidance'] = True
    if prior_guidance and result.get('attempt'):
        state.latest('mm')['context_provenance'] = dict(B_informed=True, guidance_source=prior_guidance['source_attempt'], partner_token=prior_guidance['token'], raw_B_access=False, GT_used=False)
    if disposition is not None:
        state.data['body_repair_disposition'] = disposition
    if body is not None or surface is not None or guidance is not None or prior_guidance or (disposition is not None):
        state.commit()
    return result
