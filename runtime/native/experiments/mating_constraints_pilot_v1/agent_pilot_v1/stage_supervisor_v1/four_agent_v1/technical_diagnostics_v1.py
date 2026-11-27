"""Read-only recovery of recorded technical failures without a geometry retry grant."""
import copy
import json
from pathlib import Path

from common import OWNERS, digest, object_hash, read

KEY = 'technical_readonly_v1'
REPORT = 'inspection/authored_acceptance.json'
READ_ACTIONS = {'diagnose', 'read_diagnostic', 'read_attempt', 'read_method',
    'retrieve_methods', 'read_context', 'render_views', 'inspect_B',
    'update_task_card', 'escalate', 'reinspect_stage', 'review_stage'}
FOLLOWUP_ACTIONS = READ_ACTIONS - {'reinspect_stage', 'review_stage'}


def final_review_option(state):
    pending = state.data.get('pending') or {}
    if (state.data.get('status') != 'active' or state.data.get('consultation')
            or pending.get('kind') != 'escalation' or pending.get('from_stage') != 'assembly'
            or pending.get('source_role') != 'assembly'):
        return dict(available=False)
    attempt = state.latest('assembly')
    if (not attempt or attempt.get('status') != 'accepted' or not attempt.get('receipt', {}).get('hard_pass')
            or not attempt.get('artifact_hash') or state.data.get('handoffs', {}).get('assembly')):
        return dict(available=False)
    return dict(available=True, kind='final_review_evidence', stage='assembly', owner='assembly',
        source_attempt=attempt['id'], source_artifact_hash=attempt['artifact_hash'],
        reason='Accepted assembly needs additional read-only evidence for global final review; do not change its pose, geometry or acceptance')


def followup_stage(state):
    grant = state.data.get('workflow', {}).get(KEY) or {}
    if grant.get('kind') != 'final_review_evidence':
        return None
    current = state.latest('assembly')
    if (not current or current.get('status') != 'accepted' or current['id'] != grant['current_attempt']
            or current.get('artifact_hash') != grant['source_artifact_hash']):
        raise ValueError('Final review evidence grant is stale')
    return 'assembly'


def root_for(state, attempt):
    return state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']


def authored_report(state, attempt):
    receipt = attempt.get('receipt', {}).get('authored_acceptance', {})
    path = root_for(state, attempt) / REPORT
    if (not path.is_file() or path.is_symlink() or path.stat().st_size > 4 * 1024**2
            or receipt.get('report_sha256') != digest(path)
            or attempt.get('files', {}).get(REPORT) != digest(path)):
        return None
    return read(path)


def option(state, stage=None):
    if not hasattr(state, 'directory') or not hasattr(state, 'latest'):
        return dict(available=False)
    final = final_review_option(state)
    if final['available'] and stage in (None, 'assembly'):
        return final
    stage = stage or (state.data.get('pending') or {}).get('from_stage') or state.next_stage()
    attempt = state.latest(stage) if stage else None
    if not attempt or attempt.get('status') != 'rejected':
        return dict(available=False)
    receipt = attempt.get('receipt', {})
    result = dict(available=False, stage=stage, owner=OWNERS[stage],
        source_attempt=attempt['id'], source_artifact_hash=attempt.get('artifact_hash'))
    if receipt.get('checks', {}).get('worker_completed') is False:
        result.update(available=True, kind='worker_or_inspection_failure',
            reason=receipt.get('evidence', {}).get('reason', 'Recorded worker/inspection failure'))
    if stage == 'assembly':
        report = authored_report(state, attempt)
        if report and report.get('executed') and report.get('deterministic_and_frame_invariant') is False:
            from authored_acceptance_executor_v1 import compare_repeatability
            comparison = compare_repeatability(report['measurements'], report['repeat_measurements'])
            base_ok = (report.get('base_hard_pass') is True
                and report.get('current_and_exported_pass') is True
                and bool(report.get('targeted_controls')) and all(report['targeted_controls'].values()))
            result.update(available=True, kind='measurement_repeatability',
                comparison=comparison, reinspection_available=bool(base_ok and comparison['passed']),
                reason='Frozen assembly exists; inspect technical measurements without generating a new pose')
    return result


def reinspection_option(state, stage):
    result = option(state, stage)
    if not result.get('reinspection_available'):
        return dict(available=False)
    attempt = state.latest(stage)
    from authored_acceptance_executor_v1 import output_binding
    report = authored_report(state, attempt)
    if output_binding(root_for(state, attempt)) != report.get('output_binding'):
        return dict(available=False)
    return dict(available=True, previous_attempt=attempt['id'], source_attempt=attempt['id'],
        stage='assembly', operation='reinspect', action='reinspect_stage', geometry_changed=False,
        automatic_acceptance=False, technical_reinspection=True,
        reason='Re-evaluate unchanged assembly under the user-authorized repeatability policy')


def prepare_resume(state, role, assessment):
    final = final_review_option(state)
    if role != 'global' or (not final['available'] and (not assessment or assessment.get('failure_kind') != 'technical')):
        raise PermissionError('A technical read-only continuation requires global technical classification')
    available = option(state)
    if not available['available']:
        raise ValueError('No current structured technical failure supports a read-only continuation')
    grant = dict(owner=available['owner'], stage=available['stage'],
        current_attempt=available['source_attempt'], source_attempt=available['source_attempt'],
        source_artifact_hash=available['source_artifact_hash'],
        upstream={key:value for key,value in state.data['current'].items() if key != available['stage']})
    if final['available']:
        grant.update(kind='final_review_evidence', geometry_changed=False, automatic_acceptance=False)
        return grant
    if grant['owner'] == 'assembly':
        from authored_acceptance_contract_v1 import method
        try:
            record, definition, code = method(state, current=False)
            grant['unchanged_method_version'] = object_hash([definition, code])
        except ValueError:
            pass
    return grant


def active(state, role):
    grant = state.data.get('workflow', {}).get(KEY)
    return grant if grant and grant['owner'] == role else None


def filter_actions(state, role, names):
    grant = active(state, role)
    if not grant:
        return names
    if grant.get('kind') == 'final_review_evidence':
        return [name for name in names if name in FOLLOWUP_ACTIONS]
    allowed = set(READ_ACTIONS)
    if grant.get('unchanged_method_version'):
        allowed.add('execute_stage')  # guard permits identical acceptance re-binding only
    current = state.latest(grant['stage'])
    if not current or current.get('operation') != 'reinspect':
        allowed.discard('review_stage')
    return [name for name in names if name in allowed]


def guard(state, role, action, arguments):
    grant = active(state, role)
    if not grant:
        return
    current = state.latest(grant['stage'])
    if (not current or current['id'] != grant['current_attempt']
            or current.get('artifact_hash') != grant['source_artifact_hash']
            or {key:value for key,value in state.data['current'].items() if key != grant['stage']} != grant['upstream']):
        raise ValueError('Technical read-only grant is stale after an artifact change')
    if grant.get('kind') == 'final_review_evidence':
        if current.get('status') != 'accepted' or action not in FOLLOWUP_ACTIONS:
            raise PermissionError('Final review follow-up permits evidence only; accepted geometry, pose and quality checks cannot be changed')
        return
    if action == 'execute_stage':
        parameters = arguments.get('parameters') or {}
        if (arguments.get('stage') != 'assembly' or arguments.get('operation') != 'register_acceptance'
                or object_hash([parameters.get('definition'), arguments.get('code')]) != grant.get('unchanged_method_version')):
            raise PermissionError('Read-only recovery cannot change geometry, poses or acceptance requirements/program')
        return
    if action not in READ_ACTIONS:
        raise PermissionError('Technical recovery permits read-only diagnosis and reinspection only')
    if action == 'review_stage' and (current.get('operation') != 'reinspect' or arguments.get('stage') != grant['stage']):
        raise PermissionError('Review only the freshly re-inspected artifact')


def after_action(state, role, action, result):
    grant = active(state, role)
    if not grant:
        return
    if grant.get('kind') == 'final_review_evidence':
        guard(state, role, action, {})
        reused = False
        if action == 'read_diagnostic' and result.get('status') == 'completed':
            from workflow_diagnostics_v1 import current_trial
            record = next((row for row in state.data.get('diagnostics', []) if row['id'] == result.get('id')), None)
            reused = bool(record and record.get('stage') == 'assembly'
                and result.get('scope') == record.get('scope') and current_trial(state, record, role))
        if (action in ('diagnose', 'render_views') and result.get('status') == 'completed') or reused:
            current = state.latest('assembly')
            state.data['pending'] = dict(kind='handoff', owner='assembly', stage='assembly', attempt=current['id'])
            state.data['workflow'].pop(KEY, None)
            result.update(next_action='global_final_review', accepted_assembly_preserved=True, automatic_acceptance=False)
        elif action == 'escalate':
            state.data['workflow'].pop(KEY, None)
        return
    if action == 'reinspect_stage' and result.get('status') == 'awaiting_review':
        current = state.latest(grant['stage'])
        if current.get('operation') != 'reinspect':
            raise ValueError('Technical reinspection must preserve the candidate')
        grant['current_attempt'] = current['id']
        grant['source_artifact_hash'] = current.get('artifact_hash')
    if action == 'escalate' or (action == 'review_stage' and result.get('status') == 'accepted'):
        state.data['workflow'].pop(KEY, None)


def persisted_reviews(state, role):
    if role not in ('global', 'assembly') or not hasattr(state, 'latest'):
        return {}
    stages = ('trellis', 'solid', 'candidates', 'assembly') if role == 'global' else ('candidates', 'repair', 'assembly')
    records = {}
    for stage in stages:
        identity = state.data.get('current', {}).get(stage)
        if not identity:
            continue
        attempt = state.latest(stage)
        if not attempt or attempt.get('id') != identity or attempt.get('status') != 'accepted':
            continue
        packet = dict(attempt=identity, artifact_hash=attempt.get('artifact_hash'),
            status='accepted', review=copy.deepcopy(attempt.get('review')))
        for name in ('geometry_review', 'candidate_review'):
            record = attempt.get(name)
            if (isinstance(record, dict) and record.get('verdict') == 'accepted'
                    and record.get('artifact_hash') == attempt.get('artifact_hash')
                    and attempt.get('artifact_hash')):
                packet[name] = copy.deepcopy(record)
        records[stage] = packet
    return records


def enrich(messages, state, role):
    if role not in ('global', 'assembly', 'trellis', 'mm'):
        return messages
    reviews = persisted_reviews(state, role)
    if reviews:
        messages = copy.deepcopy(messages)
        messages[0]['content'] += ('\nPersisted current-version stage reviews (existing records, not new approvals): '
            + json.dumps(reviews) + '\nUse these bound records for final connection/goal review. '
            'An omitted field in an older summary does not mean the persisted review is absent.')
    grant = active(state, role)
    available = option(state) if role == 'global' or getattr(state, 'role', lambda: None)() == role else dict(available=False)
    if not grant and not available.get('available'):
        return messages
    messages = copy.deepcopy(messages)
    if (grant or available).get('kind') == 'final_review_evidence':
        messages[0]['content'] += '\nFINAL ASSEMBLY EVIDENCE FOLLOW-UP: numeric/source and specialist reviews remain accepted. '
        messages[0]['content'] += ('Global resume_specialist opens a read-only lane for the SAME accepted assembly, '
            'not a technical-failure verdict or geometry retry. Assembly should diagnose with a focused current-pose '
            'view or measurement using the retained assembly outputs. A completed diagnostic returns the unchanged '
            'assembly to global handoff; only global may decide final visual acceptance and delivery. '
            'Do not regenerate, re-register acceptance, change pose, edit meshes or repeat successful assembly execution. '
            'State: ' + json.dumps(dict(grant=grant, option=available)))
        return messages
    notice = ('Technical faults are diagnosed in place. Global may resume_specialist with a technical '
        'recovery_assessment AND diagnosis_only:true even after two non-improving geometric trials; this creates a READ-ONLY '
        'lane, not an extra pose/mesh repair attempt. Diagnose or read current records, or use '
        'reinspect_stage when advertised. During this lane execute_stage is limited to re-registering '
        'the IDENTICAL existing acceptance definition/program on refreshed evidence. Do not generate '
        'new geometry/poses, change thresholds, or accept an old failed receipt. Review a fresh '
        'reinspection normally; escalate with concrete diagnostics if still blocked. The numerical '
        'repeatability tolerance now permits small floating differences while keeping all current '
        'and exported relation checks, wrong-pose controls and support consistency. Relationships '
        'and gross placement are the current objective; precision fit is not certified.')
    messages[0]['content'] += '\n' + notice + '\nTechnical status: ' + json.dumps(dict(grant=grant, option=available))
    return messages


def reuse_base_validation(state, attempt, root):
    """Reuse frozen basic checks only when every bound candidate output is unchanged."""
    if attempt.get('operation') != 'reinspect' or attempt.get('stage') != 'assembly':
        return None
    source = next((row for row in state.data['attempts']
        if row['id'] == attempt.get('inspection_source_attempt')), None)
    if not source:
        return None
    report = authored_report(state, source)
    if not report or report.get('base_hard_pass') is not True:
        return None
    from authored_acceptance_executor_v1 import output_binding
    if output_binding(root) != report.get('output_binding'):
        raise ValueError('Read-only assembly reinspection changed frozen candidate outputs')
    return source['id']
