import copy
from common import STAGES, digest, object_hash, read
from task_card import evidence, references, text

def enabled(state):
    return state.spec.get('v1_collaboration') is True

def basis(state):
    inputs = state.directory / 'inputs.json'
    return dict(spec_hash=state.data['spec_hash'], inputs_hash=object_hash(read(inputs)) if inputs.exists() else None, stages={stage: None if not state.latest(stage) else dict(id=state.latest(stage)['id'], artifact_hash=state.latest(stage).get('artifact_hash'), status=state.latest(stage)['status']) for stage in STAGES[:6]}, B_files={str(path.relative_to(state.directory / 'input_B')): digest(path) for path in sorted((state.directory / 'input_B').rglob('*')) if path.is_file()}, A_files={str(path.relative_to(state.directory / 'input_A')): digest(path) for path in sorted((state.directory / 'input_A').rglob('*')) if path.is_file()})

def exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(label + ' requires exactly: ' + keys)

def strings(value, label):
    if not isinstance(value, list) or not 1 <= len(value) <= 5:
        raise ValueError(label + ' requires one to five entries')
    result = [text(item, label) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(label + ' entries must be distinct')
    return result

def feedback(state, proposal):
    exact(proposal, 'usability severity hypothesis repair_direction preservation_risks evidence_ids', 'downstream_feedback')
    if proposal['usability'] not in ('usable', 'local_repair', 'upstream_rework', 'uncertain'):
        raise ValueError('Unknown downstream usability')
    if proposal['severity'] not in ('normal', 'major'):
        raise ValueError('Feedback severity must be normal or major')
    import workflow_bounded_recovery_v1 as bounded
    if not bounded.enabled(state) and proposal['usability'] in ('upstream_rework', 'uncertain') and (proposal['severity'] != 'major'):
        raise ValueError('Uncertain usability or upstream rework requires global direction')
    ids = references(proposal['evidence_ids'], evidence(state), required=True)
    candidates = state.latest('candidates')
    joint = bool(candidates and candidates['id'] in ids and candidates.get('joint_AB_observed'))
    joint = joint or any((row['id'] in ids and row.get('B_available') for row in state.data['diagnostics']))
    if not joint:
        raise ValueError('Feedback needs current joint A/B candidate or diagnostic evidence')
    result = {key: text(proposal[key], key) for key in ('hypothesis', 'repair_direction', 'preservation_risks')}
    result.update(usability=proposal['usability'], severity=proposal['severity'], evidence_ids=ids, basis=basis(state), status='recorded', author='assembly', agent_assessment_not_numeric_certification=True)
    return result

def record_feedback(state, record):
    rows = state.data.setdefault('downstream_feedback', [])
    record = dict(record, id='feedback_%03d' % len(rows), basis=basis(state))
    rows.append(record)
    if record['severity'] == 'major' or record['usability'] in ('uncertain', 'upstream_rework'):
        state.data['pending'] = dict(kind='escalation', source_role='assembly', from_stage='candidates', reason=record['hypothesis'], feedback_id=record['id'], suggested_action=record['repair_direction'])
    return record

def execution(value):
    if not isinstance(value, dict):
        raise ValueError('Repair execution must be an object')
    operation = value.get('operation')
    if operation == 'default':
        exact(value, 'operation parameters', 'Default repair execution')
        if value['parameters'] not in ({'repair_operation': 'identity'}, {'repair_operation': 'legacy_sphere_cavity'}):
            raise ValueError('Name a supported exact default repair operation')
    elif operation == 'novel':
        exact(value, 'operation code reuse_diagnostics', 'Novel repair execution')
        text(value['code'], 'repair program', 100000)
        ids = value['reuse_diagnostics']
        if not isinstance(ids, list) or len(ids) > 8 or any((not isinstance(identity, str) for identity in ids)):
            raise ValueError('Invalid repair diagnostic reuse list')
    elif operation == 'restore':
        exact(value, 'operation version_id', 'Restore execution')
        text(value['version_id'], 'version_id', 80)
    else:
        raise ValueError('Repair execution supports default, novel or restore')
    return copy.deepcopy(value)

def version(state, identity):
    record = next((row for row in state.data.get('versions', []) if row['id'] == identity), None)
    if not record or not record['eligible'] or record['basis'] != basis(state):
        raise ValueError('Version is absent, unaccepted or incompatible with current A/B, scale, candidates or protocol')
    return record

def plan(state, proposal):
    keys = 'problem cause change preserve expected_benefit risks validation exit_condition execution'
    from . import staged_repair
    if staged_repair.enabled(state):
        keys += ' validation_stages'
    if state.spec.get('structure_protection_v1'):
        keys += ' structure_contract'
    exact(proposal, keys, 'repair_plan')
    result = {key: text(proposal[key], key) for key in ('problem', 'cause', 'change', 'expected_benefit', 'risks', 'exit_condition')}
    result['preserve'] = strings(proposal['preserve'], 'preserve')
    result['validation'] = strings(proposal['validation'], 'validation')
    if staged_repair.enabled(state):
        result['validation_stages'] = staged_repair.validate_stages(result['validation'], proposal['validation_stages'])
    result['execution'] = execution(proposal['execution'])
    if state.spec.get('structure_protection_v1'):
        from structure_guard import validate_contract
        result['structure_contract'] = validate_contract(proposal['structure_contract'])
        references(result['structure_contract']['evidence_ids'], evidence(state), required=True)
    if result['execution']['operation'] == 'restore':
        version(state, result['execution']['version_id'])
    result['basis'] = basis(state)
    result['plan_id'] = object_hash(result)
    return result

def validate_plan(state, region, *, retained_attempt=None):
    record = region.get('repair_plan')
    from .technical_revision import retained_region
    if not record or record['basis'] != basis(state) and not retained_region(state, region, basis(state)):
        from .repair_approval_compatibility import authorize_review
        from .staged_repair import authorize_retained
        if not record or retained_attempt is None or not (
                authorize_retained(state, region, retained_attempt) or authorize_review(state, region, retained_attempt)):
            raise ValueError('A current jointly approved repair plan and region are required')
    if object_hash({key: value for (key, value) in record.items() if key != 'plan_id'}) != record['plan_id']:
        raise ValueError('Approved repair plan was modified')
    if region.get('status') == 'approved' and region.get('approved_contract_hash') != contract_hash(region):
        raise ValueError('Approved repair region or execution contract changed')
    return record

def contract_hash(region):
    original = object_hash({key: region[key] for key in ('coordinate_frame', 'model_hash', 'volumes', 'evidence_ids', 'repair_plan')})
    return object_hash([original, region['failure_refs']]) if 'failure_refs' in region else original

def approve_plan(state, region, accepted, checks):
    validate_plan(state, region)
    if accepted:
        if state.spec.get('structure_protection_v1'):
            record = region.get('structure_preflight', {})
            if not record.get('passed') or record.get('contract_hash') != object_hash(region['repair_plan']['structure_contract']):
                raise ValueError('Protection features must be independently measured on the current original A before approval')
            protection = region['repair_plan']['structure_contract']
            locks = state.data.setdefault('structure_contract_locks', {})
            if protection['failure_mode'] == 'local_geometry':
                fingerprint = object_hash({key: protection[key] for key in ('limits', 'protected_features')})
                previous = locks.get(region['model_hash'])
                if previous is not None and previous != fingerprint:
                    raise ValueError('Do not rewrite preservation limits/features for the same original A after seeing results; rework the upstream geometry or retain the failure')
        exact(checks, 'cause_supported preservation_addressed verification_executable', 'plan_checks')
        if any((value is not True for value in checks.values())):
            raise ValueError('Accept only a supported plan with explicit preservation and executable validation')
        if state.spec.get('structure_protection_v1') and protection['failure_mode'] == 'local_geometry':
            locks[region['model_hash']] = fingerprint
        region['approved_contract_hash'] = contract_hash(region)
        region['plan_checks'] = checks

def validate_execution(state, region, operation, parameters, code, reused):
    record = validate_plan(state, region)
    expected = record['execution']
    if operation == 'default':
        actual = dict(operation=operation, parameters={'repair_operation': parameters.get('repair_operation', 'identity')})
    elif operation == 'novel':
        actual = dict(operation=operation, code=code, reuse_diagnostics=list(reused or []))
    elif operation == 'restore':
        actual = dict(operation=operation, version_id=expected.get('version_id'))
    else:
        raise ValueError('Repair imports/reinspection must not bypass the approved execution contract')
    if actual != expected:
        raise ValueError('Repair operation differs from the approved plan; propose a revised plan/region')
    return record

def repair_review(state, attempt, proposal):
    exact(proposal, 'plan_id checks preservation reason', 'repair_assessment')
    region = next((row for row in state.data['regions'] if row['region_id'] == attempt['region_id']))
    record = validate_plan(state, region, retained_attempt=attempt)
    if proposal['plan_id'] != record['plan_id']:
        raise ValueError('Review the plan actually executed')
    checks = proposal['checks']
    if not isinstance(checks, dict) or set(checks) != set(record['validation']):
        raise ValueError('Review every approved validation item exactly once')
    if any((value not in ('pass', 'fail', 'unknown') for value in checks.values())):
        raise ValueError('Plan checks use pass, fail or unknown')
    if proposal['preservation'] not in ('preserved', 'degraded', 'uncertain'):
        raise ValueError('Report preservation independently of collision')
    if state.spec.get('structure_protection_v1') and proposal['preservation'] == 'preserved':
        guard = attempt['receipt'].get('repair_comparison', {}).get('structure_guard', {})
        if not guard.get('passed'):
            raise ValueError('A verbal preservation claim cannot override missing or failed structure measurements')
    text(proposal['reason'], 'repair assessment reason')
    return dict(copy.deepcopy(proposal), agent_assessment_not_numeric_certification=True)

def version_metrics(attempt):
    evidence_row = attempt['receipt'].get('evidence', {})
    return dict(hard_pass=attempt['receipt']['hard_pass'], feasible_pose_count=evidence_row.get('feasible_pose_count'), tested_pose_count=evidence_row.get('tested_pose_count'), minimum_overlap_mm3=evidence_row.get('minimum_overlap_mm3'), selected_pose=copy.deepcopy(evidence_row.get('selected')), export_validation=copy.deepcopy(evidence_row.get('export_validation')), acceptance_profile=attempt['receipt'].get('acceptance_profile'), overlap_is_not_structure_quality=True)

def comparison(state, attempt, proposal):
    exact(proposal, 'baseline_version structure fit recommendation reason evidence_ids', 'comparison')
    baseline = state.data.get('preferred_version')
    if proposal['baseline_version'] != baseline:
        raise ValueError('Compare with the retained preferred version, not a silently chosen baseline')
    if baseline:
        version(state, baseline)
    if proposal['structure'] not in ('preserved', 'degraded', 'uncertain'):
        raise ValueError('Unknown structure comparison')
    if proposal['fit'] not in ('improved', 'equivalent', 'worse', 'unknown'):
        raise ValueError('Unknown fit comparison')
    if not baseline and proposal['fit'] != 'unknown':
        raise ValueError('First measured assembly has no measured before-fit; report unknown delta')
    if proposal['recommendation'] not in ('prefer_current', 'keep_previous', 'retain_alternative', 'reject'):
        raise ValueError('Unknown version recommendation')
    if proposal['recommendation'] == 'keep_previous' and (not baseline):
        raise ValueError('No preferred version exists')
    ids = references(proposal['evidence_ids'], evidence(state), required=True)
    if attempt['id'] not in ids:
        raise ValueError('Comparison must cite the current measured assembly')
    text(proposal['reason'], 'comparison reason')
    repair = state.latest('repair')
    if proposal['structure'] == 'preserved' and repair.get('repair_assessment', {}).get('preservation') != 'preserved':
        raise ValueError('Unresolved repair preservation cannot be upgraded by the assembly summary')
    return dict(copy.deepcopy(proposal), measured_current=version_metrics(attempt), measured_baseline=None if not baseline else version(state, baseline)['metrics'], structure_evidence=copy.deepcopy(repair['receipt'].get('repair_comparison')), agent_assessment_not_numeric_certification=True)

def record_version(state, attempt, comparison_row):
    rows = state.data.setdefault('versions', [])
    repair = state.latest('repair')
    eligible = attempt['status'] == 'accepted' and attempt['receipt']['hard_pass'] and (comparison_row['structure'] == 'preserved') and (comparison_row['fit'] not in ('worse',)) and all((value == 'pass' for value in repair.get('repair_assessment', {}).get('checks', {}).values()))
    if state.spec.get('structure_protection_v1'):
        eligible = eligible and repair['receipt'].get('repair_comparison', {}).get('structure_guard', {}).get('passed') is True
    row = dict(id='version_%03d' % len(rows), basis=basis(state), repair_attempt=repair['id'], repair_hash=repair['artifact_hash'], assembly_attempt=attempt['id'], assembly_hash=attempt['artifact_hash'], metrics=version_metrics(attempt), comparison=comparison_row, eligible=bool(eligible), repair_assessment=copy.deepcopy(repair.get('repair_assessment')), disposition='alternative', region_id=repair.get('region_id'))
    rows.append(row)
    attempt['version_id'] = row['id']
    return row

def finalize(state, attempt, accepted, choice):
    row = next((row for row in state.data.get('versions', []) if row['id'] == attempt.get('version_id')), None)
    if not row:
        if accepted:
            raise ValueError('Assembly requires a measured before/after comparison')
        return
    if choice not in ('prefer_current', 'retain_preferred', 'retain_alternative', 'reject', 'keep_previous'):
        raise ValueError('Explicit version_choice required at final handoff')
    if accepted:
        if choice != 'prefer_current' or not row['eligible']:
            raise ValueError('Cannot complete with degraded/uncertain or unverified geometry; retain alternatives or restore and recheck')
        version(state, row['id'])
        state.data['preferred_version'] = row['id']
        row['disposition'] = 'preferred'
    else:
        if choice == 'prefer_current':
            raise ValueError('Preferred version requires acceptance')
        if choice == 'retain_preferred':
            version(state, row['id'])
            state.data['preferred_version'] = row['id']
        row['disposition'] = choice

def brief_metrics(metrics):
    if metrics is None:
        return None
    selected = metrics.get('selected_pose') or metrics.get('export_validation') or {}
    return dict(hard_pass=metrics.get('hard_pass'), acceptance_profile=metrics.get('acceptance_profile'), feasible_pose_count=metrics.get('feasible_pose_count'), selected_fit={key: selected[key] for key in ('full_B_overlap_mm3', 'engagement_mm', 'maximum_envelope_penetration_mm', 'transverse_clearances_mm', 'static_pass', 'strict_pass') if key in selected})

def snapshot(state):
    current = basis(state)
    versions = []
    for row in state.data.get('versions', [])[-6:]:
        compared = row.get('comparison', {})
        versions.append(dict(id=row['id'], eligible=row['eligible'], compatible=row['basis'] == current, disposition=row.get('disposition'), repair_attempt=row.get('repair_attempt'), assembly_attempt=row.get('assembly_attempt'), assessment={key: compared.get(key) for key in ('baseline_version', 'structure', 'fit', 'recommendation', 'reason')}, measured_current=brief_metrics(row.get('metrics')), measured_baseline=brief_metrics(compared.get('measured_baseline')), repair_assessment=row.get('repair_assessment')))
    return dict(enabled=enabled(state), workflow_version='v1', downstream_feedback=[dict(copy.deepcopy(row), current=row['basis'] == current) for row in state.data.get('downstream_feedback', [])[-1:]], preferred_version=state.data.get('preferred_version'), versions=versions, restore_offer=state.data.get('restore_offer'))

def invalidate_preference(state):
    identity = state.data.get('preferred_version')
    if identity:
        row = next((row for row in state.data['versions'] if row['id'] == identity))
        if row['basis'] != basis(state):
            state.data['preferred_version'] = None
            state.data['restore_offer'] = None
            state.data['events'].append(dict(kind='preferred_version_invalidated', version_id=identity, reason='Upstream geometry, scale, candidates or input basis changed; keep historical artifacts only'))

def public_region(region):
    result = copy.deepcopy(region)
    execution_row = result.get('repair_plan', {}).get('execution', {})
    if 'code' in execution_row:
        execution_row['code_sha256'] = object_hash(execution_row.pop('code'))
    return result
