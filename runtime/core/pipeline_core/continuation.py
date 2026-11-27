import copy
import json

from .storage import object_hash


KEY = 'assembly_continuation_v1'
POLICY = dict(version=KEY, candidate_limit=3, diagnosis_group_limit=3,
    uninformative_group_limit=2, improvement_fraction=0.05,
    connection_vocabulary='measured_static_and_custom_v1')


def enabled(state):
    value = getattr(state, 'spec', {}).get(KEY)
    if value is not None and value != POLICY:
        raise ValueError('Assembly continuation policy is not the frozen supported version')
    return value == POLICY


def store(state):
    return state.data.setdefault('workflow', {}).setdefault(KEY, dict(trials=[], diagnosis_groups=[]))


INSTRUCTIONS = '''Evidence-ranked assembly trials: select the best-supported executable relationship,
not a uniquely proven hidden design intent. Retain other plausible locations as alternatives. Equal ordinal
confidence permits a justified tie-break and actual testing; disclose ambiguity, never claim unique GT.
connection_type may be static_contact for measured seating/contact without certified retention or mobility,
or custom for a clearly specified novel relationship. Use fixed/revolute/prismatic only when supported.
An executable measured static seat need not be mislabeled as a fastened joint. Unresolved still means no
executable relationship has been specified; use the actual trial_plan hypothesis and independent measurements.
Memory is reference, not a method whitelist. After consulting current methods, even an empty retrieval permits
an authored novel candidate search/solver/measurement using existing execute_stage and acceptance registration.
Candidate acceptance includes trial_plan: interface_basis, connection_hypothesis, method_source
(novel/adapted/reused), execution, validation, ranked_candidates. Existing independent acceptance stays mandatory.
Known hard contradictions, unsupported critical structures or whole-body deformation do not become permissible.
At most THREE distinct executed hypotheses per persistent problem, keyed to physical correspondence rather
than labels. Diagnostics and technical retries are not extra candidates. Finish an already authorized improving
branch at the limit. Preserve accepted upstream; a failed pose is not an MM or TRELLIS defect.
Global must not terminate only because alternatives remain plausible, memory lacks a method, or unique intent
is unknown. Diagnose a specific missing fact, then execute the best supported trial. Missing evidence is a
nonterminal needs-evidence pause; technical blockage is separate. Failure requires actual failed trials or a
current evidenced hard blocker, never a confidence label alone.
Geometric uncertainty may request resume_specialist(diagnosis_only=true) with a current recovery_assessment.
This grants at most three related read-only computations on the SAME artifacts, not edits, regeneration, pose
changes or changed acceptance. Two groups without substantive new findings require global responsibility
judgment. Evidence reported by escalation/consultation remains usable for a later genuinely different repair.
Partial quantitative improvement is distinct from acceptance: comparable error reduction >=5% or entering the
unchanged tolerance counts only with unchanged measurement protocol and no protection regression. Otherwise
remeasure old and current artifacts with one program; never declare 3.12% passing a 3% threshold.
For comparable remeasurement include measurement_protocol (same sample selection, range, frame, statistic and
seed) and protection_metrics (named measured error quantities, lower is better) on each geometry_metrics item
or the diagnostic findings. Bind reference_mesh_sha256 and source_mesh_sha256 to the actual loaded bytes.
Put both historical and current measurements in one diagnostic when possible; new filenames alone are not progress.
After a failed actual assembly, execute_stage(stage=candidates) may select a retained alternative with a concrete
rework plan explaining why supported local repair is unavailable. This preserves MM/TRELLIS/solid, invalidates
only candidate-dependent repair/assembly checks, and still consumes the distinct-candidate trial budget.
'''


def enrich(messages, state, role):
    if not enabled(state):
        return messages
    from . import candidate_review
    import geometry_candidate_v1 as prior
    messages = copy.deepcopy(messages)
    messages[0]['content'] = messages[0]['content'].replace(prior.INSTRUCTIONS, candidate_review.INSTRUCTIONS)
    messages[0]['content'] += '\n' + INSTRUCTIONS
    records = store(state)
    from . import recovery
    issue = recovery.active_issue(state)
    context = dict(candidate_limit=3, trials=records['trials'] if role in ('assembly', 'global') else [],
        read_only_grant=records.get('grant') if (records.get('grant') or {}).get('owner') in (role, None) else None,
        progress=issue.get('progress', []) if issue and role in ('global', 'trellis') else [])
    if role in ('global', 'assembly'):
        from .checkpoint_recovery import option
        context['execution_checkpoint_recovery'] = option(state)
        context['candidate_switch_available'] = can_replace_candidate(state)
    messages[1]['content'].append(dict(type='input_text', text=json.dumps({KEY: context}, ensure_ascii=False)))
    return messages


def canonical(value):
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()
            if key not in ('id', 'name', 'description', 'reason', 'confidence', 'support', 'evidence_ids', 'hypothesis')}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def candidate_identity(state):
    attempt = state.latest('candidates')
    candidates = (attempt or {}).get('receipt', {}).get('evidence', {}).get('candidates', [])
    report = (attempt or {}).get('candidate_review', {}).get('report', {})
    chosen = next((row for row in report.get('alternatives', []) if row['id'] == report.get('selected_id')), None)
    if len(candidates) != 1 or not chosen:
        raise ValueError('A currently reviewed physical candidate is required before assembly execution')
    basis = {stage: state.latest(stage).get('artifact_hash') for stage in ('solid', 'scale') if state.latest(stage)}
    candidate = candidates[0]
    correspondence = {key: canonical(candidate[key]) for key in ('A_features', 'B_features', 'selection', 'interfaces') if key in candidate}
    if not correspondence:
        correspondence = canonical(candidate)
    return object_hash(dict(basis=basis, connection_type=chosen['connection_type'], correspondence=correspondence))


def can_replace_candidate(state):
    if not enabled(state) or state.data.get('pending') or state.data.get('consultation'):
        return False
    assembly = state.latest('assembly')
    candidate = state.latest('candidates')
    from .recovery import technical_attempt
    return bool(assembly and assembly['status'] == 'rejected' and not technical_attempt(assembly)
        and candidate and candidate['status'] == 'accepted' and state.next_stage() == 'assembly'
        and len(store(state)['trials']) < 3 and not store(state).get('grant'))


def alternative_resume(state, assessment):
    if not enabled(state) or not assessment or assessment.get('responsible_stage') not in ('candidates', 'assembly'):
        return False
    attempt = state.latest('assembly')
    from .recovery import technical_attempt
    return bool(attempt and attempt['status'] == 'rejected' and not technical_attempt(attempt)
        and len(store(state)['trials']) < 3 and assessment.get('failure_kind') == 'relation_uncertain')


def new_candidate_branch(state, stage):
    if not enabled(state):
        return False
    if stage == 'candidates':
        return can_replace_candidate(state)
    if stage == 'assembly':
        identity = candidate_identity(state)
        return len(store(state)['trials']) < 3 and all(row['identity'] != identity for row in store(state)['trials'])
    return False


def replace_candidate(state, plan):
    if not can_replace_candidate(state) or not plan or not plan.get('expected_check'):
        raise PermissionError('Candidate switch requires a failed actual trial, remaining capacity and an evidenced plan')
    state.data['events'].append(dict(kind='candidate_alternative', previous=copy.deepcopy(state.data['current']),
        plan=copy.deepcopy(plan), upstream_preserved=True, business_rollback=False))
    for stage in ('candidates', 'repair', 'assembly'):
        attempt = state.latest(stage)
        if attempt:
            attempt['status'] = 'invalidated'
    for region in state.data.get('regions', []):
        region['status'] = 'invalidated'
    state.data['handoffs'].pop('assembly', None)
    state.data.pop('repair_requested', None)
    state.services.recovery.collaboration.invalidate_preference(state)
    state.data.setdefault('workflow', {}).pop('connection_plan', None)


def begin_trial(state, stage, operation, attempt):
    if not enabled(state) or stage != 'assembly' or operation == 'reinspect':
        return
    from . import recovery
    issue = recovery.ensure_issue(state)
    identity = candidate_identity(state)
    rows = store(state)['trials']
    matching = next((row for row in rows if row['identity'] == identity), None)
    if matching:
        if attempt not in matching['attempts']:
            matching['attempts'].append(attempt)
        return
    if len(rows) >= 3:
        raise ValueError('Three actual candidate hypotheses exhausted; continue only an authorized existing branch')
    rows.append(dict(identity=identity, issue=issue['id'], attempts=[attempt],
        candidate_attempt=state.latest('candidates')['id']))


def stop_disposition(state, assessment):
    if not enabled(state) or assessment['failure_kind'] == 'technical':
        return None
    evidence = set(assessment['evidence_ids'])
    failures = [row for row in state.data['attempts'] if row['stage'] == 'assembly'
        and row['status'] == 'rejected' and row.get('receipt', {}).get('hard_pass') is False
        and not row.get('receipt', {}).get('execution_failure')]
    from .recovery import MAJOR, technical_attempt
    failures = [row for row in failures if not technical_attempt(row)]
    hard_block = assessment['failure_kind'] in MAJOR and assessment.get('upstream_defect_confirmed') and evidence
    if not failures and not hard_block:
        return 'needs_evidence'
    candidate = state.latest('candidates') or {}
    alternatives = candidate.get('candidate_review', {}).get('report', {}).get('alternatives', [])
    if failures and not hard_block and len(store(state)['trials']) < 3 and any(
            row.get('disposition') in ('alternative', 'unresolved') and not row.get('contradictions') for row in alternatives):
        raise ValueError('A retained supported alternative remains: diagnose/local repair or execute the next candidate, not final failure')
    if assessment['failure_kind'] == 'relation_uncertain' and assessment['local_repair_status'] == 'available':
        raise ValueError('An evidenced executable local/candidate option remains; attempt it rather than declare failure')
    return 'failed'
