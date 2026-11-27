import copy


class DispatchInvariantError(AssertionError):
    pass


def execute(self, role, action, args, services):
    args = services.workflow.actions.validate(self.state, role, action, copy.deepcopy(args))
    prepared_feedback = []
    if 'method_feedback' in args:
        if action not in services.base.routing.FEEDBACK_ACTIONS:
            raise PermissionError('Feedback must accompany a supported action')
        prepared_feedback = services.base.routing.prepare_feedback(self, role, args.pop('method_feedback'))
    result = execute_primary(self, role, action, args, services)
    if prepared_feedback and result.get('status') not in (
            'failed', 'execution_failed', 'controller_failure', 'rejected_before_tool', 'rejected_by_controller'):
        for record in prepared_feedback:
            if record not in self.state.data['retrievals']:
                self.state.data['retrievals'].append(record)
        self.state.commit()
    return result


def execute_primary(self, role, action, args, services):
    from . import scale_scope
    scale_record = scale_scope.before_action(self.state, role, action, args)
    from .trellis_use import guard as trellis_guard
    trellis_guard(self.state, action, args)
    from . import solid_use
    solid_question = solid_use.validate_question(self.state, action, args)
    args.pop('solid_question', None)
    if args.get('post_edit_diagnosis') is not None:
        solid_use.validate_question(self.state, 'diagnose', args['post_edit_diagnosis'])
    from .readonly import guard as technical_guard
    technical_guard(self.state, role, action, args)
    from .readonly import reserve as reserve_readonly
    reserve_readonly(self.state, role, action)
    original_technical_action = action
    review_efficiency = services.reviews
    review_efficiency.before_execution(self, role, action, args)
    diagnostic_question = None
    if action == 'diagnose' and args.get('bundle') != 'geometry_review_v1':
        diagnostic_question = args.pop('question', None)
    if action == 'diagnose' and args.get('bundle') == 'geometry_review_v1':
        import review_diagnostics_v1
        code = review_diagnostics_v1.program(self.state, role, args)
        args = dict(code=code)
    from pipeline_core import upstream as upstream
    if action == 'resume_specialist':
        from technical_diagnostics_v1 import final_review_option
        if final_review_option(self.state)['available']:
            args['diagnosis_only'] = True
        if args.get('target_stage') == 'repair' and args.get('diagnosis_only'):
            raise ValueError('Local repair entry and read-only evidence continuation are distinct actions')
    recovery_result = upstream.before_action(self.state, role, action, args)
    if recovery_result is not None:
        return recovery_result
    upstream_before = upstream.option(self.state)
    upstream_arguments = services.workflow.copy.deepcopy(args)
    for name in ('scale_question', 'scale_review', 'scale_assessment', 'scale_decision'):
        args.pop(name, None)
    from pipeline_core import recovery as bounded
    if bounded.enabled(self.state):
        args.pop('recovery_assessment', None)
    args.pop('diagnosis_only', None)
    feedback = args.get('downstream_feedback')
    if not bounded.enabled(self.state) and action == 'escalate' and feedback and (feedback['usability'] in ('uncertain', 'upstream_rework')):
        feedback['severity'] = 'major'
    if self.state.data['status'] != 'active':
        raise PermissionError('The workflow is not active')
    failure = services.workflow.submission_preflight.submission(action, args)
    if failure:
        return failure
    from . import candidate_review as geometry_candidate_v1
    geometry_review = geometry_candidate_v1.before_action(self.state, action, args)
    if action == 'read_context':
        if args['id'].startswith('interface:'):
            from .interface_delivery import read_detail
            return read_detail(self, role, args['id'], args['content_hash'],
                               args.get('pointer'), args.get('offset', 0), args.get('limit'))
        if role not in self.context_details:
            self.snapshot(role)
        result = services.workflow.context.read_detail(self.context_details[role], self.state, role, args['id'], args['content_hash'])
        if any(name in args for name in ('pointer', 'offset', 'limit')):
            from .interface_delivery import page
            result.update(page(result['content'], args.get('pointer', ''), args.get('offset', 0), args.get('limit', 24)),
                          exact_context_page=True)
        return result
    if action == 'read_diagnostic' and role == 'global':
        from .evidence_handoff import enabled
        if enabled(self.state):
            return self.backend.read_diagnostic(role, **args)
    if action == 'render_views':
        scale_scope.reserve(self.state, scale_record)
        result = self.backend.diagnostic(role, kind='render_views', parameters=args)
        scale_scope.after_action(self.state, scale_record, result)
        from .readonly import after_action
        after_action(self.state, role, action, result)
        from .evidence_handoff import after_action as handoff_after
        handoff_after(self.state, role, action, args, result)
        self.state.commit()
        return result
    if action == 'reinspect_stage':
        if not self.backend.reinspection_option(args['stage'])['available']:
            raise ValueError('Bound inspector recovery is no longer available; refresh the evidence')
        (action, args) = ('execute_stage', dict(args, operation='reinspect'))
    if action == 'work_bundle':
        return services.workflow.bundles.execute(self, role, args)
    if action == 'update_task_card':
        try:
            return services.workflow.task_card.publish(self.state, services.workflow.evidence.prepare_card(self.state, role, args))
        except (ValueError, TypeError, KeyError) as error:
            return dict(status='advisory_update_rejected', reason=str(error), new_evidence=False, geometry_action_blocked=False)
    card = args.pop('task_card', None)
    (prepared, card_error) = (None, None)
    if card is not None:
        if role != 'global' or action not in services.workflow.task_card.BUNDLED_ACTIONS:
            raise PermissionError('Advisory task cards do not grant action permissions')
        try:
            prepared = services.workflow.evidence.prepare_card(self.state, role, card)
        except (ValueError, TypeError, KeyError) as error:
            card_error = str(error)
    connection = args.pop('connection_plan', None)
    if role == 'assembly' and action == 'review_stage' and (args.get('stage') == 'candidates') and args.get('verdicts') and all((value is True for value in args['verdicts'].values())) and (connection is None):
        raise ValueError('Accept joint candidates with connection_plan: relations and current evidence_ids, in the same review')
    if connection is not None:
        if action != 'review_stage' or args.get('stage') != 'candidates':
            raise ValueError('Declare connection relations at joint candidate review')
        self.validate_connection_plan(connection)
    deferred = args.pop('resume_plan', None)
    if deferred is not None:
        if action != 'pause_task' or role != 'global':
            raise PermissionError('Only global can schedule a supported alternate route')
        deferred = services.workflow.recovery.resume_plan(self.state, deferred)
    route = args.pop('route', None)
    guard = self.state.data.get('workflow', {}).get('route_guard')
    if action == 'resume_specialist' and guard and guard.get('exhausted'):
        if not isinstance(route, str) or len(route.strip()) < 4 or route == self.state.data['workflow'].get('route', 'initial'):
            raise ValueError('Resume an exhausted program route only with a distinct supported route')
        services.workflow.task_card.references(args.get('evidence_ids', []), services.workflow.task_card.evidence(self.state), required=True)
    if action == 'execute_stage' and args.get('operation') == 'register_acceptance':
        self.check_connection_coverage(args)
    post_edit = args.pop('post_edit_diagnosis', None)
    if post_edit is not None:
        stages = ('trellis', 'cleanup', 'solid') if review_efficiency.enabled(self.state) else ('solid',)
        if action != 'execute_stage' or args.get('stage') not in stages or args.get('operation') != 'novel':
            raise ValueError('post_edit_diagnosis requires a fresh authored mesh edit')
        if post_edit.get('bundle') == 'geometry_review_v1':
            import review_diagnostics_v1
            post_edit = dict(code=review_diagnostics_v1.program(self.state, role, post_edit))
        if not isinstance(post_edit.get('code'), str):
            raise ValueError('Supply post-edit diagnostic code or the fixed geometry bundle')
        from .numeric_sandbox import preflight
        failure = preflight(post_edit['code'], self.state.spec, services.workflow.diagnostics)
        if failure:
            return dict(failure, next_action='Fix post_edit_diagnosis before executing geometry')
    with services.workflow.metrics.span('action_' + action, self.state.directory):
        scale_scope.reserve(self.state, scale_record)
        result = self.dispatch_business(role, action, args)
        if diagnostic_question is not None:
            result = dict(result, question=diagnostic_question, question_is_metadata=True)
        if solid_question is not None:
            result = dict(result, solid_question=solid_question, question_is_metadata=True)
        if post_edit is not None and result.get('status') == 'awaiting_review' and (result.get('hard_pass') is True):
            try:
                measured = self.backend.diagnostic(role, code=post_edit['code'], historical_attempts=post_edit.get('historical_attempts'))
                if post_edit.get('solid_question') is not None:
                    measured = dict(measured, solid_question=post_edit['solid_question'], question_is_metadata=True)
            except (ValueError, PermissionError, OSError) as error:
                measured = dict(status='failed', reason=str(error), geometry_verdict='not_established')
            result = dict(result, post_edit_diagnosis=measured, next_action='Inspect current receipt, views and post-edit findings; diagnose any missing evidence, then review this same artifact. Never replay a completed geometry edit to retry diagnosis.')
    review_efficiency.after_action(self.state, role, action, result)
    if connection is not None and result.get('status') == 'accepted':
        self.state.data.setdefault('workflow', {})['connection_plan'] = dict(connection, candidate_hash=self.state.latest('candidates')['artifact_hash'])
    if deferred is not None and self.state.data['status'] == 'paused_needs_evidence':
        self.state.data.setdefault('workflow', {})['defer_after_commit'] = deferred
    if route and action == 'resume_specialist' and (result.get('status') == 'specialist_resumed'):
        workflow = self.state.data.setdefault('workflow', {})
        workflow.update(route=route, route_guard=None)
    if prepared is not None:
        result['task_card_update'] = services.workflow.task_card.publish(self.state, prepared)
    elif card_error:
        result['task_card_update'] = dict(status='advisory_update_rejected', reason=card_error, primary_action_retained=True)
    geometry_candidate_v1.after_action(self.state, geometry_review, result)
    upstream.after_action(self.state, role, action, upstream_arguments, result, upstream_before)
    scale_scope.after_action(self.state, scale_record, result)
    from .readonly import after_action as technical_after
    technical_after(self.state, role, original_technical_action, result)
    from .evidence_handoff import after_action as handoff_after
    handoff_after(self.state, role, original_technical_action, upstream_arguments, result)
    self.state.commit()
    return result


def dispatch_base(self, role, action, args, services):
    state = self.state
    consultation = state.data.get('consultation')
    permitted = services.base.ADVISORY_ACTIONS if consultation else services.base.actions(role)
    if role != state.role() or action not in permitted:
        raise PermissionError('Role/action not authorized by scheduler')
    if 'method_feedback' in args or 'task_card' in args:
        raise DispatchInvariantError('Unprepared action metadata reached the business dispatcher; no recursive replay')
    if action == 'update_task_card':
        return services.base.task_card.publish(state, services.base.task_card.prepare(state, role, args))
    stage = consultation['stage'] if consultation else state.next_stage()
    if action in ('execute_stage', 'execute_known'):
        from resource_budget import pause
        check = services.check_budget
        budget_stop = check(state, args.get('stage', stage), operation=args.get('operation', 'known' if action == 'execute_known' else None))
        if budget_stop:
            return pause(state, budget_stop)
    if action == 'lookup_issue':
        return services.base.routing.lookup(self, args.get('symptoms', []), args.get('observed_stage', stage))
    if action == 'consult_role':
        target = args['role']
        if target not in ('mm', 'trellis', 'assembly') or not state.data['pending']:
            raise ValueError('Global consultation requires a specialist and pending coordination')
        symptoms = args['symptoms']
        import re
        if not symptoms or any((not isinstance(tag, str) or not re.fullmatch('[a-z][a-z_0-9]{0,59}', tag) for tag in symptoms)):
            raise ValueError('Consultation forwards semantic tags, not arbitrary B dimensions or external data')
        (method_refs, target_stage) = services.base.routing.consultation(self, target, args)
        target_stage = target_stage or next((name for name in reversed(services.base.STAGES) if services.base.OWNERS[name] == target and state.latest(name)), next((name for name in services.base.STAGES if services.base.OWNERS[name] == target)))
        self.forward_evidence(target, args.get('evidence_ids', []))
        state.data['consultation'] = dict(role=target, stage=target_stage, symptoms=symptoms, method_refs=method_refs)
        state.commit()
        return dict(status='awaiting_specialist_advice')
    if action == 'return_advice':
        state.data['histories']['global'].append(dict(action='specialist_advice', result=dict(owner=role, **args)))
        state.data['consultation'] = None
        state.commit()
        return dict(status='advice_delivered', no_artifact_mutation=True)
    if action == 'retrieve_methods':
        conceptual = args.get('conceptual', False)
        if type(conceptual) is not bool or (conceptual and (not state.spec.get('autonomous_tools_v1'))):
            raise ValueError('Conceptual cross-type retrieval requires this run to enable autonomous_tools_v1')
        result = self.memory(role).query(stage or 'assembly', args.get('symptoms', []), state.spec['attachment_type'], services.base.routing.evidence_key(state), args.get('offset', 0), services.base.routing.excluded(state, role), conceptual=conceptual)
        seen = state.data.setdefault('knowledge_summaries_seen', [])
        keys = [services.base.object_hash([role, state.scope(), row['id'], row.get('method_version')]) for row in result['methods']]
        result['new_information'] = any((key not in seen for key in keys))
        seen.extend((key for key in keys if key not in seen))
        record = dict(role=role, scope=state.scope(), symptoms=args.get('symptoms', []), offset=args.get('offset', 0), next_offset=result['next_offset'], methods=[row['id'] for row in result['methods']])
        if conceptual:
            record['conceptual'] = True
        if record not in state.data['retrievals']:
            state.data['retrievals'].append(record)
        state.commit()
        return result
    if action == 'read_method':
        if ('id' in args) == ('ref' in args):
            raise ValueError('Read by id or versioned ref, not both')
        result = self.memory(role).detail(args.get('ref', args.get('id')), args.get('case_offset', 0))
        key = services.base.object_hash([role, state.scope(), result['id'], result.get('method_version'), result.get('content_hash'), args.get('case_offset', 0)])
        seen = state.data.setdefault('knowledge_details_seen', [])
        result['new_information'] = key not in seen
        if key not in seen:
            seen.append(key)
        services.base.routing.remember_reads(self, role, result)
        state.commit()
        return result
    if action == 'cross_role_index':
        library = self.memory(role).structured()
        if library:
            return dict(index=[dict(ref=row['ref'], owner=row['owner'], issue_codes=row['issue_codes'], owner_stages=row['owner_stages'], record_kind=row['record_kind']) for row in library.index()['entries'].values() if row['owner'] != 'global'], detailed_other_role_memories_withheld=True, prefer='lookup_issue', new_information=False)
        return dict(index=services.base.read(self.memory_root / 'global/cross_role_index.json'), detailed_other_role_memories_withheld=True)
    if action == 'inspect_provenance':
        result = self.backend.provenance(role, **args)
        key = services.base.object_hash([role, result])
        seen = state.data.setdefault('provenance_seen', [])
        result['new_information'] = key not in seen
        if key not in seen:
            seen.append(key)
        state.commit()
        return result
    if action == 'read_diagnostic':
        result = self.backend.read_diagnostic(role, **args)
        key = services.base.object_hash([role, result['id'], result['code_sha256'], bool(result['program'])])
        from .diagnostic_delivery import page_identity
        key = page_identity(key, result, services.base.object_hash)
        seen = state.data.setdefault('diagnostic_reads', [])
        result['new_information'] = key not in seen
        if key not in seen:
            seen.append(key)
        state.commit()
        return result
    if action == 'execute_stage':
        if set(args) - {'stage', 'operation', 'parameters', 'plan', 'code', 'reuse_diagnostics'}:
            raise ValueError('Unknown execute_stage fields')
        return self.backend.execute(role, **args)
    if action == 'execute_known':
        entry = self.memory(role).lookup(args['id'])
        if not entry or not entry.get('executable') or entry.get('case_specific'):
            raise PermissionError('Method is not an executable method owned by this role')
        if stage not in entry.get('stages', []):
            raise ValueError('Known method does not apply at this stage')
        from knowledge.schema import applicable
        if not applicable(entry, stage, state.spec['attachment_type']):
            raise ValueError('A conceptual cross-type reference is not authorization to execute an incompatible method')
        self.memory(role).detail(entry['id'])
        current = state.latest(stage)
        evidence = current.get('receipt', {}).get('evidence', {}) if current else {}
        if entry['operation'] == 'collinear' and evidence.get('zero_area_faces') == 0:
            return dict(status='not_applicable', reason='Trusted zero-area count is zero')
        if entry['operation'] == 'shell' and evidence.get('components') not in (None, 2):
            return dict(status='not_applicable', reason='Old shell selector requires exactly two independent components')
        if entry['operation'] == 'exact_rays':
            return self.backend.diagnostic(role, kind='known', method=entry, parameters=args.get('parameters', {}))
        return self.backend.execute(role, stage, 'known', args.get('parameters', {}), args.get('plan'), method=entry)
    if action == 'review_stage':
        attempt = state.latest(args['stage'])
        services.base.verify(self.backend.root(attempt), attempt['files'])
        result = state.review(role, **args)
        from .assembly_display import enabled as display_enabled
        visual_only = args['stage'] == 'assembly' and display_enabled(state)
        if result['status'] == 'accepted' and not visual_only:
            for experience in state.data['experiences']:
                if experience['owner'] == role and attempt['id'] in experience['evidence_ids'] and self.certifiable_experience(experience):
                    self.memory(role).certify(experience['id'], [attempt['receipt']], case_ids=experience.get('case_ids'))
        return result
    if action in ('diagnose', 'inspect_B'):
        return self.backend.diagnostic(role, args.get('code'), 'inspect_b' if action == 'inspect_B' else 'numeric', reuse_diagnostics=args.get('reuse_diagnostics'), historical_attempts=args.get('historical_attempts'))
    if action == 'propose_region':
        if stage != 'repair' or state.latest('candidates')['status'] != 'accepted':
            raise ValueError('A-supported candidate acceptance required before region proposal')
        validate_proposal = lambda proposal, model_hash, evidence_ids: services.regions.validate(self, proposal, model_hash, evidence_ids)
        evidence = {row['id'] for row in state.data['diagnostics'] if row['status'] == 'completed' and row['scope'] == state.scope()}
        evidence.add(state.latest('candidates')['id'])
        evidence.update((row['preflight_id'] for row in services.base.task_card.region_failures(state)))
        requested = dict(args['proposal'])
        if services.base.collaboration.enabled(state):
            requested['repair_plan'] = services.base.collaboration.plan(state, requested.get('repair_plan'))
        proposal = validate_proposal(requested, self.backend.model_hash(), evidence)
        signature = services.base.object_hash([state.scope(), proposal])
        previous = next((row for row in services.base.task_card.region_failures(state) if row.get('signature') == signature), None)
        if previous:
            return dict(status='region_preflight_rejected', evidence_id=previous['preflight_id'], region_id=previous['region_id'], revision=previous['revision'], feedback=previous['feedback'], cached=True, new_evidence=False)
        proposal['revision'] = len(state.data['regions']) + 1
        proposal.update(status='preflight_running', scope=state.scope(), signature=signature, preflight_id='region_preflight_%03d' % proposal['revision'])
        state.data['regions'].append(proposal)
        state.commit()
        source = self.backend.latest_root('repair')
        directory = state.directory / 'regions' / ('revision_%03d' % proposal['revision'])
        root = directory / 'workspace/cases' / state.spec['case_id']
        from common import copy_tree
        from structure_guard import preflight_feedback
        result = None
        try:
            copy_tree(source / 'outputs', root / 'outputs')
            (root / 'cache').mkdir(parents=True)
            status = self.backend.run_worker(root, dict(stage='repair', operation='region', region=proposal), 'region')
            if (root / 'structure_preflight.json').is_file():
                result = services.base.read(root / 'structure_preflight.json')
                proposal['structure_preflight'] = result
            if status:
                error = services.base.read(root / 'failure.json') if (root / 'failure.json').is_file() else dict(worker_exit_code=status)
            elif state.spec.get('structure_protection_v1') and (not result or not result.get('passed') or result.get('contract_hash') != services.base.object_hash(proposal['repair_plan']['structure_contract'])):
                error = dict(reason='Missing, failed or mismatched independent structure preflight')
            elif not (root / 'region.jpg').is_file():
                error = dict(reason='Region visualization is missing')
            else:
                error = None
        except Exception as failure:
            error = dict(error_type=type(failure).__name__, reason=str(failure)[:2200])
        if error is not None:
            feedback = preflight_feedback(result, error)
            failure_key = services.base.object_hash([state.scope(), proposal['model_hash'], {key: value for (key, value) in feedback.items() if key not in ('failed_features', 'contract_hash')}, [{key: value for (key, value) in row.items() if key != 'reason'} for row in feedback['failed_features']]])
            useful = not any((row.get('failure_key') == failure_key for row in state.data['regions'][:-1]))
            proposal.update(status='preflight_rejected', feedback=feedback, feedback_hash=services.base.object_hash(feedback), failure_key=failure_key, evidence_root=str(root))
            services.base.save(directory / 'preflight_feedback.json', feedback)
            state.commit()
            return dict(status='region_preflight_rejected', evidence_id=proposal['preflight_id'], region_id=proposal['region_id'], revision=proposal['revision'], feedback=feedback, new_evidence=useful)
        proposal['image'] = str(root / 'region.jpg')
        proposal['status'] = 'awaiting_global_review'
        state.data['pending'] = dict(kind='region', region_id=proposal['region_id'], revision=proposal['revision'])
        state.commit()
        return dict(region=proposal, next_action='global_review_region', new_evidence=True)
    if action == 'review_region':
        pending = state.data['pending'] or {}
        if pending.get('kind') != 'region' or pending['region_id'] != args['region_id']:
            raise ValueError('No such pending region')
        region = next((row for row in reversed(state.data['regions']) if row['region_id'] == args['region_id']))
        if region['model_hash'] != self.backend.model_hash():
            raise ValueError('Region became stale')
        if services.base.collaboration.enabled(state):
            services.base.collaboration.approve_plan(state, region, args['accepted'], args.get('plan_checks'))
        region.update(status='approved' if args['accepted'] else 'rejected', review_reason=args['reason'])
        state.data['pending'] = None
        state.data['directive'] = args['reason']
        state.commit()
        return dict(region_status=region['status'], new_evidence=True)
    if action == 'approve_handoff':
        if services.base.collaboration.enabled(state) and (state.data['pending'] or {}).get('stage') == 'assembly':
            if args.get('accepted') or args.get('version_choice') == 'retain_preferred':
                self.backend.version_source(state.latest('assembly').get('version_id'))
        state.approve_handoff(role, **args)
        return dict(status=state.data['status'], next_role=state.role(), new_evidence=True)
    if action == 'escalate':
        if 'downstream_feedback' in args:
            if role != 'assembly' or stage != 'candidates' or (not services.base.collaboration.enabled(state)):
                raise PermissionError('Downstream feedback requires the enabled joint candidate stage')
            args = dict(args)
            record = services.base.collaboration.feedback(state, args.pop('downstream_feedback'))
            services.base.collaboration.record_feedback(state, record)
        state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=stage, **args)
        state.commit()
        return dict(status='awaiting_global_diagnosis')
    if action == 'rollback':
        evidence_ids = args.pop('evidence_ids', [])
        self.forward_evidence(services.base.OWNERS[args['target']], evidence_ids)
        state.rollback(role, **args)
        return dict(status='rolled_back', next_stage=state.next_stage(), new_evidence=True)
    if action == 'restore_version':
        if not services.base.collaboration.enabled(state) or not state.data['pending']:
            raise PermissionError('Version restoration requires pending global coordination in enabled v1')
        self.backend.version_source(args['version_id'])
        selected = services.base.collaboration.version(state, args['version_id'])
        prior_region = next((row for row in state.data['regions'] if row['region_id'] == selected['region_id']))
        state.rollback(role, 'repair', args['reason'], args['directive'])
        state.data['restore_offer'] = dict(version_id=args['version_id'], requires_new_region_approval=True, requires_independent_repair_and_assembly_checks=True, prior_region_for_reference_only=services.base.collaboration.public_region(prior_region))
        state.commit()
        return dict(status='restore_requires_fresh_plan', **state.data['restore_offer'], new_evidence=True)
    if action == 'resume_specialist':
        if not state.data['pending'] or state.data['pending']['kind'] not in ('escalation', 'no_progress', 'repeated_action', 'diagnostic_progress_review'):
            raise ValueError('Cannot bypass pending handoff or region review')
        if len(args['directive']) < 20:
            raise ValueError('A concrete changed next step is required')
        target = args.get('target_stage')
        if target is not None:
            from original_assembly_v1 import repair_entry_available
            if role != 'global' or target != 'repair' or (not repair_entry_available(state)):
                raise PermissionError('Local repair entry requires accepted upstream/candidates and pending assembly coordination')
        stage = state.next_stage() or state.data['pending'].get('from_stage')
        if stage not in services.base.OWNERS:
            raise ValueError('No supported specialist stage; preserve accepted artifacts and resolve the pending review')
        self.forward_evidence(services.base.OWNERS[stage], args.get('evidence_ids', []))
        if target == 'repair':
            state.data['repair_requested'] = True
        state.data['directive'] = args['directive']
        state.data['pending'] = None
        state.commit()
        return dict(status='specialist_resumed', directive=args['directive'], **dict(target_stage='repair', requires_region_and_plan_approval=True, upstream_preserved=True) if target else {})
    if action == 'remember_experience':
        references = args.pop('evidence_ids')
        valid = {row['id'] for row in state.data['attempts'] if row.get('status') not in ('running', 'invalidated')}
        valid |= {row['id'] for row in state.data['diagnostics'] if row.get('status') == 'completed' and row.get('scope') == state.scope()}
        if not references or not set(references).issubset(valid):
            raise ValueError('Experience needs recorded evidence')
        entry = dict(args, owner=role, stages=[] if role == 'global' else [name for name in services.base.STAGES if services.base.OWNERS[name] == role])
        if args.get('method_ref'):
            entry['stages'] = self.memory(role).lookup(args['method_ref']).get('stages', [])
        record = self.memory(role).remember(entry, dict(run=str(state.directory), references=references, scope=state.scope()))
        state.data['experiences'].append(dict(owner=role, id=record['id'], evidence_ids=references, case_ids=[record['evidence_case_id']] if record.get('evidence_case_id') else None, execution_backed=False))
        state.commit()
        return dict(id=record['id'], maturity=record['maturity'])
    if action == 'pause_task':
        if role != 'global':
            state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=stage, reason=args['reason'], suggested_action='Global diagnose the blocker before deciding whether to stop')
            state.commit()
            return dict(status='awaiting_global_stop_or_rework_decision')
        from pipeline_core import recovery as bounded
        if bounded.enabled(state):
            bounded.stop(state, args['reason'])
        else:
            state.data.update(status='paused_needs_evidence', stop_reason=args['reason'])
        state.commit()
        return dict(status=state.data['status'])
    raise ValueError('Unknown action')


def validate_connection_plan(self, plan, services):
    if not isinstance(plan, dict) or set(plan) != {'relations', 'evidence_ids'}:
        raise ValueError('Connection plan requires relations and current evidence_ids')
    services.workflow.task_card.references(plan['evidence_ids'], services.workflow.task_card.evidence(self.state), required=True)
    from workflow_connection_v1 import validate
    validate(plan)


def check_connection_coverage(self, args, services):
    definition = args.get('parameters', {}).get('definition')
    code = args.get('code')
    if isinstance(code, str):
        compile(code, '<registered_acceptance>', 'exec')
    from authored_acceptance_contract_v1 import definition as validate_definition
    definition = validate_definition(definition)
    workflow = self.state.data.setdefault('workflow', {})
    plan = workflow.get('connection_plan')
    candidate = self.state.latest('candidates')
    if plan and plan.get('candidate_hash') == candidate.get('artifact_hash'):
        from workflow_connection_v1 import validate
        required = validate(plan)
        declared = {row['id'] for row in definition['requirements']}
        if not required <= declared:
            raise ValueError('Acceptance omits required connection measurement IDs in definition.requirements: ' + ', '.join(sorted(required - declared)) + '. Declared IDs: ' + ', '.join(sorted(declared)) + '. Use the exact planned IDs; executor_checks remain independent and counterexamples reference IDs via violates.')
