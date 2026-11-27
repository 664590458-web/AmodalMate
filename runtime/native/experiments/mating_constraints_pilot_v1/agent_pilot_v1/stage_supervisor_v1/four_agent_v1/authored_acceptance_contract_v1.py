import copy
import json
import math
import re

import numpy as np

from common import digest, object_hash, read, save, verify


SCHEMA = 'agent_acceptance_v1'
MEMORY_PREFIX = 'agent_acceptance_definition_v1\n'
RAW = 'outputs/solid_repair_final/raw.npz'
REPAIRED = 'outputs/stage_repair/repaired.npz'
SCALE = 'outputs/scale_then_axis_v1/observation/scale_only.json'
CANDIDATES = 'outputs/agent_frozen/candidates.json'


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', value):
        raise ValueError('Use a short lowercase identifier, not a path')
    return value


def text(value):
    if not isinstance(value, str) or not 12 <= len(value.strip()) <= 1600:
        raise ValueError('Explain each goal, applicability and counterexample in 12..1600 characters')


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError('Measurements and bounds must be finite numbers, not booleans')
    return value


def definition(value):
    fields = {'schema', 'name', 'goal', 'conditions', 'exclusions', 'requirements', 'parameters', 'counterexamples'}
    if not isinstance(value, dict) or set(value) != fields or value['schema'] != SCHEMA:
        raise ValueError('Acceptance definition requires exactly the advertised schema fields')
    identifier(value['name'])
    for name in ('goal', 'conditions', 'exclusions'):
        text(value[name])
    encoded = json.dumps(value, allow_nan=False)
    if len(encoded.encode()) > 24000 or not isinstance(value['parameters'], dict):
        raise ValueError('Definition must be bounded JSON with a parameters object')
    requirements = value['requirements']
    if not isinstance(requirements, list) or not 1 <= len(requirements) <= 8:
        raise ValueError('Declare 1..8 required geometric relations')
    identities = set()
    for row in requirements:
        if not isinstance(row, dict) or set(row) != {'id', 'description', 'unit', 'min', 'max'}:
            raise ValueError('Requirement needs id, description, unit, min and max')
        identity = identifier(row['id'])
        if identity in identities:
            raise ValueError('Duplicate requirement id')
        identities.add(identity)
        text(row['description'])
        if row['unit'] not in ('mm', 'degrees', 'mm2', 'mm3', 'dimensionless'):
            raise ValueError('Explicit geometric units are required')
        if finite(row['min']) > finite(row['max']):
            raise ValueError('Invalid frozen measurement interval')
    examples = value['counterexamples']
    if not isinstance(examples, list) or not 1 <= len(examples) <= 8:
        raise ValueError('Supply 1..8 targeted wrong-assembly counterexamples')
    seen, covered = set(), set()
    for row in examples:
        if not isinstance(row, dict) or set(row) != {'id', 'reason', 'violates', 'rotation', 'translation_mm'}:
            raise ValueError('Counterexample needs id, reason, violates, rotation and translation_mm')
        identity = identifier(row['id'])
        if identity in seen or identity in ('selected', 'exported'):
            raise ValueError('Duplicate counterexample id')
        seen.add(identity)
        text(row['reason'])
        targets = row['violates']
        if (not isinstance(targets, list) or not targets or any(not isinstance(item, str) for item in targets)
                or len(set(targets)) != len(targets) or not set(targets).issubset(identities)):
            raise ValueError('Counterexample must target declared requirements')
        rotation = np.asarray(row['rotation'], dtype=float)
        translation = np.asarray(row['translation_mm'], dtype=float)
        if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(rotation).all()
                or not np.isfinite(translation).all() or np.linalg.norm(translation) > 1e6
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0)
                or abs(np.linalg.det(rotation) - 1) > 1e-9):
            raise ValueError('Counterexamples must be finite proper rigid transforms of A, in B coordinates')
        if np.allclose(rotation, np.eye(3), atol=1e-12, rtol=0) and np.linalg.norm(translation) < 1e-10:
            raise ValueError('An unchanged pose is not a counterexample')
        covered.update(targets)
    if covered != identities:
        raise ValueError('Every required relation needs a targeted rejecting counterexample')
    return copy.deepcopy(value)


def root_for(state, attempt):
    return state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']


def source(state):
    repair = state.latest('repair')
    attempt = repair if repair and repair['status'] == 'accepted' else state.latest('candidates')
    if not attempt or attempt['status'] != 'accepted':
        raise ValueError('Current accepted A/B candidates are required before registering acceptance')
    return root_for(state, attempt), REPAIRED if attempt['stage'] == 'repair' else RAW


def required(state):
    from autonomous import uses_generic
    candidates = state.latest('candidates')
    root = root_for(state, candidates) if candidates else None
    return uses_generic(state.spec['attachment_type'], root=root)


def basis(state):
    root, mesh = source(state)
    dependencies = {}
    for stage in ('solid', 'candidates', 'repair'):
        attempt = state.latest(stage)
        if stage == 'repair' and (not attempt or attempt['status'] == 'invalidated'):
            continue
        if not attempt or attempt['status'] != 'accepted':
            raise ValueError('Acceptance requires accepted current upstream artifacts')
        verify(root_for(state, attempt), attempt['files'])
        dependencies[stage] = dict(id=attempt['id'], artifact_hash=attempt['artifact_hash'])
    fixed = read(state.directory / 'inputs.json')['B']
    verify(state.directory / 'input_B', fixed)
    return dict(dependencies=dependencies, A_sha256=digest(root / mesh), scale_sha256=digest(root / SCALE),
        candidates_sha256=digest(root / CANDIDATES), B_files=fixed,
        diagnostics=[dict(id=row['id'], result_hash=row['result_hash']) for row in state.data['diagnostics']
                     if row.get('owner') == 'assembly' and row.get('status') == 'completed'],
        frozen_code=object_hash(read(state.directory / 'release.json')['files']))


def registry(state):
    return state.data.setdefault('authored_acceptance', dict(active=None, methods={}))


def method(state, identity=None, current=True):
    store = registry(state)
    identity = identity or store['active']
    record = store['methods'].get(identity)
    if not record:
        raise ValueError('Register an agent-authored acceptance program before generic assembly')
    path = state.directory / 'acceptance_methods' / record['id']
    if path.is_symlink() or any((path / name).is_symlink() for name in record['files']):
        raise ValueError('Acceptance package must use regular immutable files')
    verify(path, record['files'])
    contract = definition(read(path / 'definition.json'))
    code = (path / 'validator.py').read_text()
    if object_hash([contract, code]) != record['method_version']:
        raise ValueError('Acceptance definition or program changed')
    if current and record['basis'] != basis(state):
        raise ValueError('Acceptance binding is stale: rederive parameters and register against current evidence')
    return record, contract, code


def register(state, contract, code, change_reason=None):
    contract = definition(contract)
    if not isinstance(code, str) or not 1 <= len(code.encode()) <= 16000:
        raise ValueError('Acceptance Python must be 1..16000 bytes')
    compile(code, '<agent-authored-acceptance>', 'exec')
    bound = basis(state)
    version = object_hash([contract, code])
    identity = 'acceptance_' + object_hash([version, bound])[:24]
    store = registry(state)
    previous = store['methods'].get(store['active'])
    if previous and previous['method_version'] != version:
        text(change_reason)
    if identity not in store['methods']:
        path = state.directory / 'acceptance_methods' / identity
        path.mkdir(parents=True, exist_ok=False)
        save(path / 'definition.json', contract)
        (path / 'validator.py').write_text(code)
        store['methods'][identity] = dict(id=identity, method_version=version, basis=bound,
            files={name: digest(path / name) for name in ('definition.json', 'validator.py')},
            previous=store['active'], change_reason=change_reason, owner='assembly')
    else:
        method(state, identity)
    changed = store['active'] != identity
    store['active'] = identity
    state.commit()
    return dict(status='acceptance_registered', method_id=identity, method_version=version,
        required_checks=[row['id'] for row in contract['requirements']], new_information=changed,
        new_evidence=False, executed=False, automatic_acceptance=False)
