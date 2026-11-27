from pathlib import Path

from .storage import digest, object_hash


POLICY = 'engineering_guard_v1'
STATUS = 'paused_engineering_fault'


def binding():
    directory = Path(__file__).parent
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        workspace_guard_sha256=digest(directory / 'workspace_guard.py'),
        preflight_sha256=digest(directory / 'engineering_preflight.py'))


def enabled(state):
    if POLICY not in state.spec:
        return False
    if state.spec[POLICY] != binding():
        raise ValueError('Engineering guard requires its exact frozen binding')
    return True


def held(state):
    if not enabled(state):
        return False
    fault = state.data.get('engineering_fault')
    if not fault:
        return False
    from .technical_revision import enabled as revision_enabled
    if revision_enabled(state) and fault.get('agent_correction'):
        return False
    state.data.update(status=STATUS, stop_reason='Engineering failure requires verified operator recovery; no automatic replay')
    state.commit()
    return True


def classify(evidence):
    text = str(evidence)
    if evidence.get('error_type') in ('ModuleNotFoundError', 'ImportError') or 'ModuleNotFoundError:' in text:
        return 'missing_dependency'
    if 'Prediction may not access scoring/source geometry:' in text or 'GT/CAD/score forbidden' in text:
        return 'workspace_isolation'
    if evidence.get('error_type') == 'FileNotFoundError':
        return 'missing_input_or_tool'
    if 'Worker returned without its required regular output:' in text:
        return 'worker_output_contract'
    category = evidence.get('category')
    if category in ('worker_launch', 'worker_output_contract', 'worker_execution', 'engineering_preflight', 'workload_exceeded'):
        return category
    return None


def block(state, evidence, *, location, attempt=None, inputs=None):
    if not enabled(state) or not isinstance(evidence, dict):
        return None
    category = classify(evidence)
    if not category:
        return None
    identity = dict(category=category, location=location, inputs=inputs or {},
        spec_sha256=digest(state.directory / 'spec.json'),
        release_sha256=digest(state.directory / 'release.json'))
    if (state.directory / 'inputs.json').is_file():
        identity['inputs_sha256'] = digest(state.directory / 'inputs.json')
    if (state.directory / 'engineering/preflight.json').is_file():
        identity['environment_preflight_sha256'] = digest(state.directory / 'engineering/preflight.json')
    fault = dict(identity, fingerprint=object_hash(identity), geometry_verdict='not_established',
        evidence=evidence, automatic_replay=False, available_agent_recovery_actions=[], attempt=attempt,
        recovery='Operator must verify environment/input repair in a new authorized run; never auto-resume')
    state.data.setdefault('engineering_faults', []).append(fault)
    state.data['engineering_fault'] = fault
    held(state)
    return dict(status=STATUS, attempt=attempt, technical_failure=fault,
        hard_pass=False, geometry_verdict='not_established', next_action=None, new_evidence=True)


def block_attempt(backend, attempt, receipt):
    evidence = receipt.get('evidence', {})
    if receipt.get('checks', {}).get('worker_completed') is not False:
        return None
    from . import technical_continuation
    if technical_continuation.enabled(backend.state.spec) and not classify(evidence):
        evidence = dict(evidence, category='worker_execution')
    artifacts = {row['id']: row.get('artifact_hash') for row in backend.state.data.get('attempts', [])}
    inputs = {stage: dict(attempt=identity, artifact_hash=artifacts.get(identity))
        for stage, identity in attempt.get('dependencies', {}).items()}
    result = block(backend.state, evidence, location=attempt['stage'], attempt=attempt['id'], inputs=inputs)
    if result:
        attempt['status'] = 'technical_blocked'
        receipt['geometry_verdict'] = 'not_established'
        from .technical_revision import program_failure
        correction = program_failure(backend.state, attempt, evidence)
        if correction:
            fault = backend.state.data['engineering_fault']
            fault.update(agent_correction=correction,
                available_agent_recovery_actions=correction['available_agent_recovery_actions'],
                recovery='Original specialist may correct the program within existing recovery and usage limits')
            backend.state.data.update(status='active', stop_reason=None)
            result.update(status='program_correction_required', technical_failure=fault,
                next_action='Correct the authored program, diagnose, or escalate; never approve absent output',
                available_agent_recovery_actions=correction['available_agent_recovery_actions'])
        backend.state.commit()
    return result
