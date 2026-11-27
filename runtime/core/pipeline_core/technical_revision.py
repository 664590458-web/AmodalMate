import ast
import copy
from pathlib import Path
import re

from .storage import digest, object_hash

POLICY = 'v18_technical_revision_v1'
RETAINED = 'v18_technical_retained_bindings_v1'
INSTRUCTIONS = '''TECHNICAL CORRECTION: a verified case-local authored program error is not a geometry
review. Inspect the structured failure, retain the accepted upstream inputs, and choose a substantively
changed program, targeted diagnosis, or global escalation. Existing recovery, no-progress and usage
limits still apply. Never remove geometry-validity assertions merely to export a result. For manifold
construction check and report each contour, extrusion and union separately to identify the first failing
operation. Candidate support is at most 512 real, source-bound faces; select representative supporting
patches with evidence, never truncate the first 512. No permission, source, resource or scope bypass.
Numerical or visual acceptance and downstream review remain mandatory after successful execution.
For a verified failed solid program, correction from its retained accepted inputs does not require a
confirmed material-defect review of the absent solid. This is not permission to edit an accepted solid:
successful output still needs independent solid validity and fresh visual review.'''
INSTRUCTIONS += '''
Repair operation=approved resolves to the latest source-valid approved execution contract. Actual code,
parameters and geometric region determine repetition, not the word approved or approval ID. Changed
approved programs or regions may run within existing budgets; unchanged code and comment-only edits
cannot obtain unlimited retries. Historical approvals are audit records, not simultaneous execution choices.
Failed independent solid technical admission supports targeted correction without inventing a visual
material defect; cite the failed attempt and retain source/scope checks. Consulting new evidence does not
consume an extra trial; actual local execution does. Missing measured candidate contact constraints must
be corrected, not accepted as collision-free assembly or silently regenerated.'''


def binding():
    directory = Path(__file__).parent
    files = ('technical_revision.py', 'cleanup_visual.py', 'recovery_choice.py', 'recovery.py',
        'engineering.py', 'execution_loop.py', 'technical_continuation.py', 'context.py', 'collaboration.py',
        'state_dependencies.py', 'trellis_use.py', 'evidence_handoff.py', 'backend.py')
    return dict(version=POLICY, files={name: digest(directory / name) for name in files})


def enabled(state):
    value = state.spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Technical revision requires its exact frozen binding')
    return True


def migration_overlay(source_spec, target_spec, state):
    allowed = {POLICY, 'cleanup_visual_review_v1', 'global_recovery_choice_v1', 'engineering_guard_v1',
        'case_technical_continuation_v1', 'stage_scoped_repair_review_v1', 'trellis_display_ready_v1',
        'diagnostic_handoff_delivery_v1'}
    changes = {key for key in source_spec.keys() | target_spec.keys() if source_spec.get(key) != target_spec.get(key)}
    if not changes <= allowed:
        raise ValueError('Only the reviewed technical policies may migrate; no business changes')
    result = dict(source_spec_hash=object_hash(source_spec),
        replaced={key: dict(present=key in source_spec, value=copy.deepcopy(source_spec.get(key))) for key in changes},
        regions={row['region_id']: object_hash(row) for row in state.get('regions', []) if row['status'] == 'approved'},
        cleanup={row['id']: dict(artifact_hash=row.get('artifact_hash'), binding=copy.deepcopy(row['cleanup_visual']))
            for row in state.get('attempts', []) if row.get('cleanup_visual') and row['status'] != 'invalidated'})
    if RETAINED in source_spec:
        result['previous'] = copy.deepcopy(source_spec[RETAINED])
    return result


def retained(state):
    if not enabled(state) or RETAINED not in state.spec:
        return None
    value = state.spec[RETAINED]
    original = copy.deepcopy(state.spec)
    layer = value
    while layer is not None:
        original.pop(RETAINED)
        for key, previous in layer['replaced'].items():
            if previous['present']:
                original[key] = copy.deepcopy(previous['value'])
            else:
                original.pop(key, None)
        if 'previous' in layer:
            original[RETAINED] = copy.deepcopy(layer['previous'])
        if object_hash(original) != layer['source_spec_hash']:
            raise ValueError('Retained authorization no longer matches the exact prior protocol')
        layer = layer.get('previous')
    return value


def retained_layers(state):
    value = retained(state)
    while value is not None:
        yield value
        value = value.get('previous')


def cleanup_policy(state, attempt):
    for value in retained_layers(state):
        old = value.get('cleanup', {}).get(attempt['id'])
        if not old:
            continue
        if old['artifact_hash'] != attempt.get('artifact_hash') or old['binding'] != attempt.get('cleanup_visual'):
            raise ValueError('Retained cleanup evidence changed')
        return old['binding']['policy']
    return None


def retained_region(state, region, current_basis):
    for value in retained_layers(state):
        if value['regions'].get(region.get('region_id')) != object_hash(region):
            continue
        source = region['repair_plan']['basis']
        if (source['spec_hash'] == value['source_spec_hash']
                and dict(source, spec_hash=current_basis['spec_hash']) == current_basis):
            return True
    return False


def correction_source(state, stage, operation, plan):
    if not enabled(state):
        return None
    correction = (state.data.get('engineering_fault') or {}).get('agent_correction')
    if not correction:
        return None
    source = state.latest(stage)
    if (not source or source['id'] != correction['attempt'] or source['stage'] != correction['stage']
            or source['status'] != 'technical_blocked'
            or source.get('receipt', {}).get('checks', {}).get('worker_completed') is not False):
        raise ValueError('Program correction requires its current failed attempt')
    if operation != 'novel' or not plan or source['id'] not in plan.get('evidence_ids', []):
        raise ValueError('Program correction needs a changed authored program and its failed attempt evidence')
    if any(state.data['current'].get(key) != value for key, value in correction['dependencies'].items()):
        raise ValueError('Program correction dependencies changed')
    if program_failure(state, source, source['receipt'].get('evidence', {})) != correction:
        raise ValueError('Program correction no longer matches the verified worker failure')
    return correction


def region_identity(region):
    return object_hash(dict(model_hash=region['model_hash'], coordinate_frame=region['coordinate_frame'],
        volumes=sorted({object_hash(volume) for volume in region['volumes']})))


def changed_authorization(state, stage, attempt):
    if not enabled(state) or stage != 'repair':
        return False
    old = next((row for row in state.data.get('regions', []) if row['region_id'] == attempt.get('region_id')), None)
    if not old:
        return False
    current = next((row for row in reversed(state.data['regions'])
        if row['status'] == 'approved' and row['model_hash'] == old['model_hash']), None)
    if not current or not current.get('approved_contract_hash'):
        return False
    from .collaboration import validate_plan
    validate_plan(state, current)
    return (region_identity(current) != region_identity(old)
        or execution_identity(current['repair_plan']['execution']) != execution_identity(old['repair_plan']['execution']))


def execution_identity(execution):
    value = copy.deepcopy(execution)
    if 'code' in value:
        value['code'] = code_identity(value['code'])
    return object_hash(value)


def selected_region(state, model_hash=None):
    from .collaboration import validate_plan
    candidates = [row for row in reversed(state.data.get('regions', []))
        if row['status'] == 'approved' and (model_hash is None or row['model_hash'] == model_hash)]
    if not candidates:
        return None
    validate_plan(state, candidates[0])
    return candidates[0]


def resolved_arguments(state, arguments):
    value = copy.deepcopy(arguments)
    if value.get('stage') == 'repair' and value.get('operation') == 'approved':
        region = selected_region(state)
        if region is None:
            raise ValueError('Approved repair requires a source-bound executable contract')
        value.update(region['repair_plan']['execution'])
    return value


def solid_validity_correction(state, stage, operation, plan):
    if not enabled(state) or stage != 'solid' or operation not in ('novel', 'known'):
        return False
    attempt = state.latest(stage)
    if not attempt or attempt.get('status') != 'rejected' or attempt['id'] not in (plan or {}).get('evidence_ids', []):
        return False
    checks = attempt.get('receipt', {}).get('checks', {})
    if not (checks.get('worker_completed') is True and checks.get('finite_mesh') is True
            and (checks.get('closed_solid') is False or checks.get('boolean_usable') is False)):
        return False
    if any(state.data['current'].get(key) != value for key, value in attempt['dependencies'].items()):
        raise ValueError('Solid validity correction dependencies changed')
    from .storage import verify_files
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    if not attempt.get('files'):
        raise ValueError('Solid validity correction needs retained output evidence')
    verify_files({str(root / name): checksum for name, checksum in attempt['files'].items()})
    return True


def consumed_evidence(state, issue):
    if 'repair_evidence' in issue:
        return issue['repair_evidence']
    identities = {row['attempt'] for row in issue.get('local_reviews', [])}
    attempts = [row for row in state.data['attempts'] if row['id'] in identities]
    if not attempts:
        return issue['evidence_seen']
    cutoff = max(row['started_at'] for row in attempts)
    created = {}

    def collect(value, stamp):
        if isinstance(value, dict):
            identity = value.get('id')
            if isinstance(identity, str) and identity.startswith('diagnostic_') and value.get('status') == 'completed':
                created[identity] = min(stamp, created.get(identity, float('inf')))
            for child in value.values():
                collect(child, stamp)
        elif isinstance(value, list):
            for child in value:
                collect(child, stamp)

    for transaction in state.data.get('transactions', []):
        if transaction.get('status') == 'completed' and transaction.get('finished_at'):
            collect(transaction.get('result'), transaction['finished_at'])
    return [row['id'] for row in state.data.get('diagnostics', [])
        if row.get('status') == 'completed' and created.get(row['id'], 0) <= cutoff]


def code_identity(code):
    try:
        return object_hash(ast.dump(ast.parse(code), include_attributes=False))
    except SyntaxError:
        return object_hash(code.strip())


def program_failure(state, attempt, evidence):
    if not enabled(state) or attempt.get('operation') != 'novel':
        return None
    from .technical_continuation import shared_failure
    if shared_failure(evidence) or evidence.get('resource_observation', {}).get('stop_reason'):
        return None
    reason = evidence.get('reason', '')
    candidate_contract = (attempt.get('stage') == 'candidates' and evidence.get('worker_exit_code') == 1
        and reason == 'Collision freedom alone is not assembly; at least one measured contact is required')
    if not candidate_contract and (not reason.startswith('Sandbox failed:') or 'File "/program.py", line ' not in reason):
        return None
    terminal = reason.strip().splitlines()[-1]
    kind = 'ValueError' if candidate_contract else terminal.split(':', 1)[0]
    if kind not in ('NameError', 'UnboundLocalError', 'SyntaxError', 'AssertionError', 'ValueError',
                    'TypeError', 'IndexError', 'KeyError', 'ZeroDivisionError'):
        return None
    directory = state.directory / 'attempts' / attempt['id']
    root = directory / 'workspace/cases' / state.spec['case_id']
    program = directory / 'sandbox/program.py'
    if not program.is_file() or program.is_symlink():
        return None
    from .storage import verify_files, read
    verify_files({str(root / name): checksum for name, checksum in attempt.get('files', {}).items()})
    code = program.read_text()
    job = read(directory / 'worker_job.json')
    if job.get('code') != code or job.get('stage') != attempt['stage'] or job.get('operation') != 'novel':
        raise ValueError('Failed program does not match the submitted worker job')
    if candidate_contract and (attempt.get('receipt', {}).get('checks', {}).get('worker_completed') is not False
            or 'validate_constraints' not in evidence.get('executor_log_tail', '')):
        return None
    return dict(origin='agent_program', scope='case', attempt=attempt['id'], stage=attempt['stage'],
        exception=kind, message=terminal, line_numbers=re.findall(r'File "/program.py", line (\d+)', reason),
        code_sha256=digest(program), code_identity=code_identity(code),
        dependencies=copy.deepcopy(attempt['dependencies']), output_valid=False,
        geometry_verdict='not_established', available_agent_recovery_actions=['diagnose', 'execute_stage', 'escalate'])


def before_correction(state, stage, operation, plan):
    if not enabled(state):
        return
    fault = state.data.get('engineering_fault') or {}
    correction = correction_source(state, stage, operation, plan)
    if not correction:
        return
    source = state.latest(stage)
    from . import recovery
    store = recovery.initialize(state)
    if store.get('action_program_identity') == correction['code_identity']:
        raise ValueError('Program correction cannot replay unchanged code or comment-only edits')
    assessment = dict(issue_id=recovery.ensure_issue(state)['id'], failure_kind='technical',
        responsible_stage=stage, evidence_ids=[source['id']], reason='Verified local authored-program correction')
    identity = 'program_correction:' + source['id']
    recovery.check_budget(state, stage)
    recovery.record_recovery(state, identity, stage, 'program_correction', assessment)
    fault['resolution'] = dict(kind='bounded_agent_correction', recovery_id=identity)
    state.data.pop('engineering_fault')


def register_program(state, arguments):
    if enabled(state):
        from .recovery import initialize
        initialize(state)['action_program_identity'] = code_identity(resolved_arguments(state, arguments).get('code') or '')


def enrich(messages, state, role):
    if not enabled(state):
        return messages
    import json
    if role in ('global', 'assembly') and state.next_stage() == 'repair' and state.data.get('regions'):
        selected = selected_region(state)
        if selected:
            messages = copy.deepcopy(messages)
            messages.append(dict(role='user', content=json.dumps(dict(selected_repair_execution=dict(
                region_id=selected['region_id'], plan_id=selected['repair_plan']['plan_id'],
                approved_contract_hash=selected['approved_contract_hash'],
                execution_identity=execution_identity(selected['repair_plan']['execution']),
                historical_approvals_are_not_selected=True)), ensure_ascii=False)))
    fault = state.data.get('engineering_fault') or {}
    correction = fault.get('agent_correction')
    if not correction:
        return messages
    from .schema import OWNERS
    if role not in ('global', OWNERS[correction['stage']]):
        return messages
    output = copy.deepcopy(messages)
    output.append(dict(role='user', content=[dict(type='input_text', text=json.dumps(dict(
        technical_correction=correction, instructions=INSTRUCTIONS,
        overrides='For this verified local authored failure only, operator-only retry instructions are superseded. '
            'Use a changed program from accepted upstream, not the incomplete output; do not review missing geometry.'),
        ensure_ascii=False))]))
    return output
