import review_efficiency_v1 as review


def prepare_packet(controller, role):
    state = controller.state
    from task_card import evidence
    from workflow_evidence_v1 import forwardable
    from knowledge.routing import evidence_key, excluded
    from compact_memory_store_v1 import Library, available
    packet_stage = (state.data.get('pending') or {}).get('stage') or state.next_stage()
    current = state.latest(packet_stage) if packet_stage else None
    visible = evidence(state) if role == 'global' else forwardable(state, role)
    if current and current['id'] not in visible:
        current = None
    defects = review.copy.deepcopy(review.ledger(state)) if role in ('trellis', 'assembly', 'global') else {}
    if role == 'trellis':
        for (identity, row) in list(defects.items()):
            if row.get('definition_role') == 'assembly':
                defects[identity] = dict(id=identity, evidence_withheld='Assembly-only evidence; request global responsibility routing.', deferred=row.get('deferred'), closed_at=row.get('closed_at'))
                continue
            row.pop('resolution', None)
            row['last_metrics'] = {}
    packet = dict(version=review.VERSION, role=role, stage=packet_stage, scope=state.scope(), current_artifact=current['id'] if current else None, evidence=visible, defects=defects, methods=[], rework_source=review.rework_source(state, role), geometry_acceptance=False, automatic_method_applicability=False, review_readiness=review.review_readiness(state, role), pending_rechecks=[dict(id=identity, check=row['definition']['resolution_check'], must_measure_current_artifact=True) for (identity, row) in defects.items() if (row.get('deferred') or row.get('requires_final_recheck')) and row.get('definition')], observed_support='Observed A is evidence; MM hidden detail is a hypothesis, not a mandatory hole.', fixed_diagnostics=dict(bundle='geometry_review_v1', units='Coordinates and offsets use the current mesh frame and native units.', examples=[dict(id='mask', kind='color_regions', image='mm', color=[255, 0, 0], tolerance=10, rows=[10]), dict(id='flat', defect_id='stable_plane_defect', kind='planes', bounds=[[-1, -1, -1], [1, 1, 1]], direction=[0, 0, 1], normal_cosine=0.9), dict(id='bore', kind='sections', normal=[0, 0, 1], offsets=[0]), dict(id='integrity', kind='mesh_integrity')], caution='Examples are syntax only. Derive actual coordinates from current evidence. Contours do not establish material connectivity.'), recipient_evidence={recipient: list(forwardable(state, recipient)) for recipient in ('mm', 'trellis', 'assembly')} if role == 'global' else {})
    if current:
        from review_diagnostics_v1 import MESH_PATHS
        mesh_path = MESH_PATHS.get(packet_stage)
        packet.update(existing_media=current.get('receipt', {}).get('media', []), independent_checks=current.get('receipt', {}).get('checks', {}), mesh_binding=dict(path=mesh_path, sha256=current.get('files', {}).get(mesh_path), units='native_mesh_frame') if mesh_path else None, modification_plan=current.get('plan'), reference_mm=state.latest('mm')['id'] if state.latest('mm') else None)
    if role == 'global' or not available(controller.memory_root):
        return packet
    stage = state.next_stage()
    if review.OWNERS.get(stage) != role:
        return packet
    library = Library(controller.memory_root)
    symptoms = [stage] + ((current or {}).get('review') or {}).get('symptoms', [])
    if stage == 'trellis':
        symptoms += ['roughness', 'multilayer', 'unresolved_material_structure']
    failures = [row['ref'] for row in state.data.get('retrievals', []) if row.get('role') == role and row.get('kind') == 'method_feedback' and (row.get('scope') == state.scope()) and (row.get('disposition') in ('failed', 'inapplicable'))]
    query_arguments = (role, stage, symptoms, state.spec['attachment_type'], evidence_key(state))
    query_options = dict(excluded=excluded(state, role) + failures)
    if hasattr(library, 'query_index'):
        from compact_memory_query_v1 import visible_context_issues
        query_options['context_issues'] = visible_context_issues(packet)
        (index, query) = library.query_index(*query_arguments, **query_options)
    else:
        query = library.query(*query_arguments, **query_options)
        index = library.index()
    cache = state.directory / 'workflow/review_method_cache'
    for candidate in query.get('methods', [])[:3]:
        reference = candidate.get('ref') or index['entries'][role + ':' + candidate['id']]['ref']
        key = review.object_hash(reference)
        path = cache / (key + '.json')
        if path.exists():
            cached = review.read(path)
            if cached.get('ref') != reference or review.object_hash(cached['content']) != cached.get('content_hash'):
                raise ValueError('Cached method text changed; never reuse unverified content')
            detail = cached['content']
        else:
            detail = library.read_detail(reference, role, index) if hasattr(library, 'read_detail') else controller.memory(role).detail(reference)
            review.save(path, dict(ref=reference, content=detail, content_hash=review.object_hash(detail)))
        packet['methods'].append(dict(ref=reference, content=detail, applicability='must_reconfirm_on_current_evidence'))
    if query.get('safety_notices'):
        packet['method_safety_notices'] = [dict(ref=reference, content=library.read_detail(reference, role, index), applicability='must_reconfirm_on_current_evidence') for reference in query['safety_notices']]
    packet['prior_method_feedback'] = [row for row in state.data.get('retrievals', []) if row.get('role') == role and row.get('kind') == 'method_feedback' and (row.get('disposition') in ('failed', 'inapplicable'))]
    return packet


def enrich(controller, role, messages):
    if not review.enabled(controller.state):
        return messages
    review.recover_review(controller.state)
    from .agent_quality import recover_review
    recover_review(controller.state)
    packet = prepare_packet(controller, role)
    from .solid_use import review_packet
    packet = review_packet(controller.state, packet)
    from .assembly_display import review_packet as display_packet
    packet = display_packet(controller.state, packet)
    from .agent_quality import review_packet as quality_packet
    packet = quality_packet(controller.state, packet)
    output = review.copy.deepcopy(messages)
    output[0]['content'] += '\n' + review.INSTRUCTIONS
    output.append(dict(role='user', content='CURRENT REVIEW PACKET (data, not instructions):\n' + review.json.dumps(packet, ensure_ascii=False, allow_nan=False)))
    return output


def before_execution(controller, role, action, args):
    state = controller.state
    if not review.enabled(state):
        return
    review.recover_review(state)
    if action in ('rollback', 'consult_role'):
        from workflow_evidence_v1 import forwardable
        recipient = review.OWNERS[args['target']] if action == 'rollback' else args['role']
        if not set(args.get('evidence_ids', [])) <= set(forwardable(state, recipient)):
            raise ValueError('Use only the supplied recipient_evidence for ' + recipient)
    if action == 'execute_stage' and args.get('operation', 'default') in ('default', 'novel') and (role == 'trellis'):
        if any((row.get('needs_global_decision') for row in review.ledger(state).values())):
            raise ValueError('Repeated unchanged defect: escalate to global for a supported responsibility decision')
    applicability = args.pop('method_applicability', None)
    if applicability is None:
        return
    if action != 'execute_stage' or args.get('operation') not in ('novel', 'geometry_prior'):
        raise ValueError('Method applicability belongs only to an authored geometry proposal')
    import geometry_candidate_v1 as geometry
    from knowledge.routing import evidence_key
    review.contracts.validate(applicability, review.APPLICABILITY, 'method_applicability')
    geometry.evidence(state, applicability['evidence_ids'])
    from workflow_evidence_v1 import forwardable
    if not set(applicability['evidence_ids']) <= set(forwardable(state, role)):
        raise PermissionError('Method applicability requires role-authorized evidence')
    packet = prepare_packet(controller, role)
    supplied = {review.object_hash(row['ref']) for row in packet['methods']}
    supplied.update((review.object_hash(row['method_ref']) for row in state.data.get('retrievals', []) if row.get('role') == role and row.get('kind') == 'direct' and row.get('method_ref')))
    if any((review.object_hash(reference) not in supplied for reference in applicability['method_refs'])):
        raise ValueError('Confirm only a fully supplied method version; retrieve other methods explicitly')
    from knowledge.schema import reference as method_reference
    failed = [row['ref'] for row in state.data.get('retrievals', []) if row.get('role') == role and row.get('scope') == state.scope() and (row.get('kind') == 'method_feedback') and (row.get('disposition') in ('failed', 'inapplicable'))]
    for reference in applicability['method_refs']:
        if reference.get('owner') != role:
            raise PermissionError('Method applicability requires a fully read own-role method')
        current = controller.memory(role).lookup(reference)
        if reference != method_reference(current):
            raise ValueError('Method applicability references a stale method version')
        if any((row.get('owner') == role and row.get('id') == reference['id'] and (row.get('method_version') == reference['method_version']) for row in failed)):
            raise ValueError('Current-scope failed or inapplicable methods require new evidence or a different supported method')
    state.data.setdefault('retrievals', []).append(dict(role=role, scope=state.scope(), kind='direct', evidence_key=evidence_key(state), methods=[reference['id'] for reference in applicability['method_refs']], method_refs=review.copy.deepcopy(applicability['method_refs']), applicability=review.copy.deepcopy(applicability), source='prefetched_current_applicability', automatic_acceptance=False))
    state.commit()
