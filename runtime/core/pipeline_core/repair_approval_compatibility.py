import copy
from pathlib import Path

from . import engineering, numeric_sandbox
from .storage import digest, object_hash


POLICY = 'retained_repair_approval_v1'
ENGINEERING_KEYS = {engineering.POLICY, numeric_sandbox.POLICY}
ATTEMPT_KEYS = ('id', 'stage', 'owner', 'operation', 'dependencies', 'region_id',
    'repair_plan_id', 'artifact_hash', 'files', 'receipt')


def implementation():
    return {name: digest(Path(__file__).with_name(name)) for name in
        ('repair_approval_compatibility.py', 'collaboration.py')}


def target_spec(spec):
    return {key: value for key, value in spec.items() if key != POLICY}


def attempt_record(attempt):
    result = {key: copy.deepcopy(attempt.get(key)) for key in ATTEMPT_KEYS}
    if isinstance(result.get('receipt'), dict):
        result['receipt'].pop('review_status', None)
    return result


def action_signature(state, role, before, action, arguments):
    values = ['workflow_convergence_v1', role, before, action, arguments]
    if action == 'diagnose' and numeric_sandbox.enabled(state.spec):
        values.append({numeric_sandbox.POLICY: state.spec[numeric_sandbox.POLICY]})
    if POLICY in state.spec and action == 'review_stage' and arguments.get('stage') == 'repair':
        values.append({POLICY: object_hash(state.spec[POLICY])})
    return object_hash(values)


def validate_changes(source, target):
    if POLICY in source:
        raise ValueError('Chained repair approval migrations require a separate explicit review')
    changes = {key for key in set(source) | set(target) if source.get(key) != target.get(key)
        or (key in source) != (key in target)}
    if not changes or not changes <= ENGINEERING_KEYS:
        raise ValueError('Retained approval permits only the verified numeric sandbox/engineering change')
    for module in (engineering, numeric_sandbox):
        if target.get(module.POLICY) != module.binding():
            raise ValueError('Retained approval requires current numeric and engineering bindings')
    return {key: dict(present=key in source, value=copy.deepcopy(source.get(key))) for key in sorted(changes)}


def validate_retained(state, region, attempt):
    from . import collaboration
    if (region.get('status') != 'approved' or
            region.get('approved_contract_hash') != collaboration.contract_hash(region)):
        raise ValueError('Retained repair needs an unchanged approved region and plan')
    plan = region['repair_plan']
    if object_hash({key: value for key, value in plan.items() if key != 'plan_id'}) != plan.get('plan_id'):
        raise ValueError('Retained repair plan changed')
    if (not attempt or state.latest('repair') is not attempt or attempt.get('stage') != 'repair'
            or attempt.get('status') not in ('awaiting_review', 'accepted')
            or attempt.get('region_id') != region['region_id']
            or attempt.get('repair_plan_id') != plan['plan_id']
            or attempt.get('receipt', {}).get('hard_pass') is not True):
        raise ValueError('Compatibility is limited to the retained independently checked repair output')
    current = collaboration.basis(state)
    if dict(plan['basis'], spec_hash=current['spec_hash']) != current:
        raise ValueError('Repair inputs, upstream geometry, scale or candidates changed')
    expected_dependencies = {stage: row['id'] for stage, row in current['stages'].items() if row}
    if attempt.get('dependencies') != expected_dependencies:
        raise ValueError('Retained repair dependency identities changed')
    files = attempt.get('files')
    if not files or object_hash(files) != attempt.get('artifact_hash'):
        raise ValueError('Retained repair artifact manifest changed')
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    if not root.resolve().is_relative_to(state.directory.resolve()):
        raise ValueError('Retained repair leaves its run')
    for name, checksum in files.items():
        path = root / name
        if (Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(root.resolve()) or digest(path) != checksum):
            raise ValueError('Retained repair file changed: ' + name)


def binding(state, source_spec):
    from . import collaboration
    attempt = state.latest('repair')
    if not attempt:
        raise ValueError('No retained repair output')
    region = next((row for row in state.data['regions'] if row['region_id'] == attempt.get('region_id')), None)
    if not region:
        raise ValueError('No retained repair approval')
    changes = validate_changes(source_spec, target_spec(state.spec))
    if object_hash(source_spec) != region['repair_plan']['basis']['spec_hash']:
        raise ValueError('Source spec does not match the original approved plan')
    validate_retained(state, region, attempt)
    return dict(version=POLICY, implementation=implementation(), run=str(state.directory.resolve()),
        source_spec_hash=object_hash(source_spec), target_spec_hash=object_hash(target_spec(state.spec)),
        previous_values=changes, region_id=region['region_id'],
        contract_hash=collaboration.contract_hash(region), attempt=attempt_record(attempt),
        scope='retained_output_review_only')


def authorize_review(state, region, attempt):
    from . import collaboration
    record = state.spec.get(POLICY)
    if POLICY not in state.spec:
        return False
    if not isinstance(record, dict) or not record:
        raise ValueError('Retained repair compatibility binding is malformed')
    if (record.get('version') != POLICY or record.get('implementation') != implementation()
            or record.get('scope') != 'retained_output_review_only'
            or record.get('run') != str(state.directory.resolve())
            or state.data['spec_hash'] != object_hash(state.spec)
            or record.get('target_spec_hash') != object_hash(target_spec(state.spec))):
        raise ValueError('Retained repair compatibility binding is stale or belongs to another run')
    source = copy.deepcopy(target_spec(state.spec))
    previous = record.get('previous_values', {})
    if not previous or not set(previous) <= ENGINEERING_KEYS:
        raise ValueError('Invalid retained approval configuration delta')
    for key, value in previous.items():
        if value['present']:
            source[key] = value['value']
        else:
            source.pop(key, None)
    if (validate_changes(source, target_spec(state.spec)) != previous
            or object_hash(source) != record.get('source_spec_hash')
            or record.get('source_spec_hash') != region['repair_plan']['basis']['spec_hash']
            or record.get('region_id') != region['region_id']
            or record.get('contract_hash') != collaboration.contract_hash(region)
            or record.get('attempt') != attempt_record(attempt)):
        raise ValueError('Retained repair approval evidence changed')
    validate_retained(state, region, attempt)
    return True


def checkpoint(state):
    from . import collaboration
    if not collaboration.enabled(state):
        return None
    identity = state.data.get('current', {}).get('repair')
    attempt = next((row for row in state.data.get('attempts', []) if row.get('id') == identity), None)
    if not attempt or attempt.get('status') != 'awaiting_review':
        return None
    region = next((row for row in state.data.get('regions', [])
        if row['region_id'] == attempt.get('region_id')), None)
    if region is None:
        raise ValueError('Retained repair is missing its approval region')
    plan = collaboration.validate_plan(state, region, retained_attempt=attempt)
    return dict(attempt=identity, plan_id=plan['plan_id'], review_authorized=True,
        automatic_acceptance=False, new_execution_authorized=False)


def readiness(state, body):
    if POLICY not in state.spec:
        return
    attempt = state.latest('repair')
    if not attempt or attempt.get('status') not in ('awaiting_review', 'accepted'):
        return
    approval = body['action_readiness']
    for row in approval.get('repair_approvals', []):
        if row['region_id'] != attempt.get('region_id'):
            continue
        region = next(item for item in state.data['regions'] if item['region_id'] == row['region_id'])
        try:
            authorize_review(state, region, attempt)
        except (ValueError, OSError, KeyError, TypeError) as error:
            row.update(current_contract=False, retained_review_authorized=False, reason=str(error))
        else:
            row.pop('reason', None)
            row.update(current_contract=True, retained_review_authorized=True,
                authorization_scope='retained_output_review_only', new_execution_authorized=False,
                plan_id=region['repair_plan']['plan_id'], validation=region['repair_plan']['validation'])
    approval['repair_rule'] = ('Retained-output compatibility, when verified, permits only review of the exact '
        'already-produced repair under its unchanged original plan. It does not authorize another edit, '
        'renew region approval, waive validation, reset recovery or accept geometry. New execution still '
        'requires a current plan/region approval through the existing process.')
