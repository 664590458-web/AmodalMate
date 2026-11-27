import copy
from pathlib import Path

from . import action_dispatch, body_actions
from .schema import OWNERS
from .storage import digest, object_hash


def dispatch(controller, role, action, arguments, services):
    state = controller.state
    services.resilience.verify_binding(state.directory)
    args = copy.deepcopy(arguments)
    unified = 'workflow_convergence_v1' in state.spec
    identity, window = controller.diagnostic_window()
    extension = args.pop('diagnostic_extension', None)
    if 'diagnostic_extension' in arguments:
        current = set(state.data['current'].values()) | {row['id'] for row in state.data['diagnostics']
            if row['scope'] == state.scope()}
        if (role != 'global' or action != 'resume_specialist' or window['extension'] and not unified
                or not isinstance(extension, dict) or set(extension) != {'question', 'evidence_ids'}
                or not isinstance(extension['question'], str) or not 20 <= len(extension['question']) <= 1000
                or not isinstance(extension['evidence_ids'], list) or not extension['evidence_ids']
                or not set(extension['evidence_ids']) <= current):
            raise ValueError('One explicit current-evidence diagnostic extension per unchanged geometry')
    if (not unified and action in ('diagnose', 'inspect_b') and not state.data.get('consultation')
            and window['count'] >= 3 + 2 * bool(window['extension'])):
        if role != state.role() or role == 'global':
            raise PermissionError('Only the active specialist may request its diagnostic window')
        state.data['pending'] = dict(kind='diagnostic_progress_review', source_role=role,
            from_stage=window['stage'], target_stage=window['stage'],
            reason='Bounded diagnostic window reached; execute a supported hypothesis, extend one discriminating measurement, or record an unresolved capability.',
            evidence_ids=[row['id'] for row in state.data['diagnostics'][-3:]])
        state.commit()
        return dict(status='global_coordination_required', new_evidence=False, new_information=False)
    hypothesis = None
    if 'geometry_hypothesis' in args:
        if not (role == 'global' and action == 'resume_specialist' or role in ('trellis', 'assembly')
                and action == 'execute_stage' and args.get('operation') == 'novel' and OWNERS.get(args.get('stage')) == role):
            raise ValueError('Attach hypothesis only to the existing supported execution or resumption action')
        hypothesis = controller.hypothesis(args.pop('geometry_hypothesis'), role)
    diagnostic_count = len(state.data['diagnostics'])
    transactions = {row['id']: row for row in state.data.get('transactions', [])}
    try:
        result = dispatch_trial(controller, role, action, args, services)
    except Exception:
        for index, row in enumerate(state.data.get('transactions', [])):
            original = transactions.get(row['id'])
            if original is not None and original is not row:
                original.clear()
                original.update(row)
                state.data['transactions'][index] = original
        state.commit()
        raise
    if extension is not None:
        window['extension'] = extension
    new_diagnostics = state.data['diagnostics'][diagnostic_count:]
    window['count'] += (sum(row.get('status') == 'completed' and not row.get('dependency_reuse_of')
        for row in new_diagnostics) if unified else len(new_diagnostics))
    if hypothesis:
        recipient = state.role() if role == 'global' else role
        record = dict(proposal=hypothesis, scope=state.scope(), recipient=recipient,
            status='hypothesis_not_acceptance', automatic_acceptance=False)
        state.data.setdefault(services.resilience.POLICY, {})['hypothesis'] = record
        if action == 'execute_stage' and state.latest(args['stage']):
            state.latest(args['stage'])['geometry_hypothesis'] = record
    state.commit()
    if new_diagnostics:
        services.compact_temporary(state, identities={row['id'] for row in new_diagnostics})
    if action == 'execute_stage' and args.get('stage') == 'assembly':
        failure = services.resilience.acceptance_execution_failure(state.latest('assembly'))
        if failure:
            result['execution_classification'] = failure
    return result


def dispatch_trial(controller, role, action, args, services):
    state = controller.state
    services.mm.verify_binding(state.directory)
    if role != state.role() or state.data['status'] != 'active':
        raise PermissionError('Only the scheduled active role can act')
    arguments = copy.deepcopy(args)
    extension = arguments.pop('mm_retry_extension', None)
    if extension is not None:
        known = {row['id'] for row in state.data['attempts'] + state.data.get('diagnostics', [])}
        if (role != 'global' or action != 'resume_specialist' or state.next_stage() != 'mm'
                or state.data.get(services.mm.POLICY, {}).get('retry_extension')
                or not isinstance(extension, dict) or set(extension) != {'reason', 'evidence_ids'}
                or not isinstance(extension['reason'], str) or not extension['reason'].strip()
                or not isinstance(extension['evidence_ids'], list) or not extension['evidence_ids']
                or not set(extension['evidence_ids']).issubset(known)):
            raise ValueError('One evidence-backed global MM retry extension is available via existing resume_specialist')
    is_prior = role == 'mm' and action == 'execute_stage' and arguments.get('stage') == 'mm' and arguments.get('operation') == 'geometry_prior'
    reuse = None
    if is_prior:
        arguments, reuse = services.mm.reuse_proposal(controller.backend, arguments)
        if reuse is None and controller.trial_count() >= controller.trial_limit():
            return controller.escalate_mm()
    count = len(state.data['attempts'])
    if state.spec.get(services.repair.POLICY) != services.repair.policy_binding():
        raise ValueError('Frozen repair tools policy changed')
    with services.proposal_reuse(state, role, reuse):
        if 'deferred_validation' in arguments:
            if role != 'assembly' or action != 'return_advice':
                raise PermissionError('Only consulted assembly return_advice can reconcile deferred validation')
            if set(arguments) - {'advice', 'evidence_ids', 'deferred_validation'} or not isinstance(arguments.get('advice'), str):
                raise ValueError('Use ordinary advice/evidence_ids plus deferred_validation')
            previous = copy.deepcopy(state.data)
            try:
                resolution = services.resolve_deferred(state, arguments['deferred_validation'])
                forwarded = {key: value for key, value in arguments.items() if key != 'deferred_validation'}
                forwarded['advice'] += '\nReconciled into ' + resolution['version_id'] + '; normal global approval still required.'
                result = body_actions.execute(controller, role, action, forwarded, services)
            except Exception:
                state.data = previous
                state.commit()
                raise
            result = dict(result, deferred_validation=resolution)
        else:
            result = body_actions.execute(controller, role, action, arguments, services)
    if extension is not None:
        state.data.setdefault(services.mm.POLICY, {})['retry_extension'] = extension
    if is_prior and len(state.data['attempts']) > count:
        attempt = state.latest('mm')
        attempt['mm_review_policy'] = services.mm.POLICY
        if reuse:
            attempt['proposal_reuse'] = reuse
            state.data.setdefault(services.mm.POLICY, {}).setdefault('reused_proposals', []).append(reuse['key'])
    if extension is not None or is_prior:
        state.commit()
    if (role == 'mm' and action == 'review_stage' and arguments.get('stage') == 'mm'
            and state.latest('mm')['status'] == 'rejected' and controller.trial_count() >= controller.trial_limit()):
        result = dict(result, efficiency_handoff=controller.escalate_mm())
    return result


def dispatch_leaf(controller, role, action, args, services):
    state = controller.state
    services.emit_event(dict(role=role, action=action, stage=state.next_stage(), event='starting'))
    if action == 'read_method' and 'case_offset' in args:
        raise ValueError('Method-only memory has no historical case pagination; use id or ref')
    try:
        entry = None
        if action == 'read_method':
            entry = controller.memory(role).lookup(args.get('ref', args.get('id')))
            if str(entry.get('procedure', '')).startswith(services.acceptance.contract.MEMORY_PREFIX):
                if role != 'assembly' or not services.acceptance.b_available(state, role):
                    raise PermissionError('B-informed acceptance examples require authorized downstream assembly')
        result = dispatch_specialized(controller, role, action, args, services)
        if entry and str(entry.get('procedure', '')).startswith(services.acceptance.contract.MEMORY_PREFIX):
            memory = controller.memory(role)
            library = memory.structured()
            path = library.path(entry['program_relative']) if library else Path(entry['code_path'])
            code = path.read_text()
            if path.is_symlink() or digest(path) != entry['code_sha256'] or (library and object_hash(code) != entry['program_hash']):
                raise ValueError('Archived acceptance program changed')
            result.pop('code_withheld', None)
            result.update(code=code, acceptance_definition=services.acceptance.contract.definition(
                services.acceptance.json.loads(entry['procedure'][len(services.acceptance.contract.MEMORY_PREFIX):])),
                code_usage='Adaptation example only. Re-derive current face selections/parameters, register and execute on current A/B. No direct execute_known or inherited pass.')
        if action == 'review_stage' and args.get('stage') == 'assembly':
            attempt = state.latest('assembly')
            from .assembly_display import enabled as display_enabled
            if not display_enabled(state):
                services.acceptance.remember_attempt(controller, attempt)
                result['acceptance_experience'] = attempt.get('acceptance_experience')
    finally:
        state.commit()
    services.emit_event(dict(role=role, action=action, stage=state.next_stage(), status=state.data['status'], event='finished'))
    return result


def dispatch_specialized(controller, role, action, args, services):
    state = controller.state
    if action == 'diagnose' and 'bundle' in args:
        if (role != 'assembly' or state.data['status'] != 'active' or state.role() != role
                or not services.assembly.b_available(state, role) or state.data['pending'] or state.data.get('consultation')):
            raise PermissionError('Standard A/B diagnostics require active authorized assembly')
        checks = args.get('checks', list(services.assembly.CHECKS))
        if (set(args) - {'bundle', 'checks'} or args['bundle'] != 'assembly_health_v1'
                or not isinstance(checks, list) or not checks or len(set(checks)) != len(checks)
                or not set(checks).issubset(services.assembly.CHECKS)):
            raise ValueError('Unknown diagnostic bundle/checks or unexpected overrides')
        repair = state.latest('repair')
        parameters = dict(bundle='assembly_health_v1', checks=sorted(checks),
            use_repaired=bool(repair and repair['status'] == 'accepted'))
        return controller.backend.standard_diagnostic(parameters)
    if action == 'restore_version':
        record = next((row for row in state.data.get('versions', []) if row['id'] == args.get('version_id')), {})
        if record.get('geometry_source'):
            return services.original.restore_original(controller, role, args)
    return action_dispatch.dispatch_base(controller, role, action, args, services)
