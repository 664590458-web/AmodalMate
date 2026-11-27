import copy
import secrets
import sys

import numpy as np
import trimesh

from common import SUP, digest, load, manifest, read, save, verify
from authored_acceptance_contract_v1 import CANDIDATES, REPAIRED, SCALE, definition, finite



REPEATABILITY_RTOL = 1e-5
REPEATABILITY_ATOL = 1e-6


def compare_repeatability(first, repeated):
    differences = []
    passed = set(first) == set(repeated)
    for label, values in first.items():
        other = repeated.get(label, {})
        passed = passed and set(values) == set(other)
        for key, value in values.items():
            repeat = other.get(key)
            if repeat is None:
                differences.append(dict(case=label, metric=key, passed=False, reason='missing repeated measurement'))
                passed = False
                continue
            a, b = value['value'], repeat['value']
            finite_values = bool(np.isfinite(a) and np.isfinite(b))
            delta = abs(a-b) if finite_values else None
            limit = REPEATABILITY_ATOL + REPEATABILITY_RTOL * abs(b) if finite_values else None
            supports = value['A_faces'] == repeat['A_faces'] and value['B_faces'] == repeat['B_faces']
            decision = value['passed'] == repeat['passed']
            stable = bool(finite_values and delta <= limit and supports and decision)
            passed = passed and stable
            differences.append(dict(case=label, metric=key, first=a if np.isfinite(a) else None,
                repeated=b if np.isfinite(b) else None, difference=delta, tolerance=limit,
                unit=value.get('unit'), support_consistent=supports,
                decision_consistent=decision, passed=stable))
    return dict(passed=bool(passed), rtol=REPEATABILITY_RTOL, atol=REPEATABILITY_ATOL,
        semantics='Numerical repeatability only; physical relation intervals unchanged',
        differences=differences)


def sandbox(code, inputs, directory):
    adaptive = SUP.parent / 'adaptive_repair_v1'
    saved_common = sys.modules['common']
    try:
        legacy = load('common', adaptive / 'common.py')
        legacy.ROOT = SUP
        isolated = load('four_authored_acceptance_sandbox', adaptive / 'sandbox.py')
        isolated.ROOT = adaptive
        result = isolated.execute(code, inputs, directory, seconds=90)
    finally:
        sys.modules['common'] = saved_common
    result.update(B_mounted=True, geometry_acceptance=False, expected_outcomes_mounted=False)
    save(directory / 'execution.json', result)
    if result['status'] != 'executed':
        raise ValueError('Acceptance sandbox failed: ' + result['status'] + ' ' + result['stderr'][-1200:])
    output = directory / 'work/measurements.json'
    if output.is_symlink() or not output.is_file() or output.stat().st_size > 262144:
        raise ValueError('A regular measurements.json up to 256 KiB is required')
    return read(output)


def support(indices, count, field='face_support'):
    if not isinstance(indices, list):
        raise ValueError(field + ': expected a list of actual face indices, received ' + type(indices).__name__)
    if not 1 <= len(indices) <= 512:
        raise ValueError(field + ': received ' + str(len(indices)) + ' face indices; permitted 1..512. '
            'Cite measurement-specific supporting faces, not every mesh face. Do not truncate arbitrary faces or change geometry/thresholds.')
    for position, index in enumerate(indices):
        if type(index) is not int or not 0 <= index < count:
            raise ValueError(field + '[' + str(position) + ']: invalid index ' + repr(index)
                + '; expected integer in [0, ' + str(count) + '). Use the actual supplied mesh, not historical face indices.')
    if len(set(indices)) != len(indices):
        raise ValueError(field + ': duplicate face indices; cite unique actual supporting faces')
    return sorted(indices)


def measurements(output, lookup, contract):
    if not isinstance(output, dict) or set(output) != {'measurements'} or not isinstance(output['measurements'], list):
        raise ValueError('Output measurements only; agent cannot supply passed, verdicts or thresholds')
    requirements = {row['id']: row for row in contract['requirements']}
    result = {}
    for row in output['measurements']:
        if not isinstance(row, dict) or set(row) != {'case_id', 'values'}:
            raise ValueError('Each measurement row requires case_id and values')
        identity = row['case_id']
        if not isinstance(identity, str) or identity not in lookup or identity in result:
            raise ValueError('Unknown or duplicate measurement case')
        if not isinstance(row['values'], dict) or set(row['values']) != set(requirements):
            raise ValueError('All required relations must be measured for every case')
        record = lookup[identity]
        values = {}
        for key, value in row['values'].items():
            if not isinstance(value, dict) or set(value) != {'value', 'A_faces', 'B_faces'}:
                raise ValueError('Each relation needs numeric value and A_faces/B_faces support')
            numeric = finite(value['value'])
            criterion = requirements[key]
            values[key] = dict(value=numeric, A_faces=support(value['A_faces'], len(record['A'].faces), identity + '.' + key + '.A_faces'),
                B_faces=support(value['B_faces'], len(record['B'].faces), identity + '.' + key + '.B_faces'), unit=criterion['unit'],
                passed=criterion['min'] <= numeric <= criterion['max'])
        result[identity] = values
    if set(result) != set(lookup):
        raise ValueError('Missing measurement cases')
    return {lookup[key]['label']: value for key, value in result.items()}


def cases(moving, fixed, exported, contract):
    result = [dict(label='selected', A=moving, B=fixed),
              dict(label='exported', A=exported['A'], B=exported['B'])]
    for example in contract['counterexamples']:
        altered = exported['A'].copy()
        altered.vertices = altered.vertices @ np.asarray(example['rotation']).T + np.asarray(example['translation_mm'])
        result.append(dict(label=example['id'], A=altered, B=exported['B']))
    if len({row['label'] for row in result}) != len(result):
        raise ValueError('Counterexample ids selected/exported are reserved')
    return result


def measure_batch(code, contract, examples, directory, runner):
    generator = np.random.default_rng(secrets.randbits(64))
    rotation, unused = np.linalg.qr(generator.normal(size=(3, 3)))
    rotation[:, 0] *= np.linalg.det(rotation)
    translation = generator.normal(size=3) * 10
    inputs = directory / 'input'
    inputs.mkdir(parents=True, exist_ok=False)
    lookup, requests = {}, []
    for index in generator.permutation(len(examples)):
        row = examples[index]
        identity = secrets.token_hex(12)
        lookup[identity] = row
        request = dict(id=identity)
        for side in ('A', 'B'):
            mesh = row[side]
            filename = identity + '_' + side + '.npz'
            np.savez(inputs / filename, vertices=mesh.vertices @ rotation.T + translation, faces=mesh.faces)
            request[side] = filename
        requests.append(request)
    save(inputs / 'request.json', dict(schema='agent_acceptance_measurements_v1', units='mm',
        parameters=contract['parameters'], requirements=[dict(id=row['id'], unit=row['unit'])
            for row in contract['requirements']], cases=requests))
    frozen = manifest(inputs)
    output = runner(code, inputs, directory / 'sandbox')
    verify(inputs, frozen)
    if manifest(inputs) != frozen:
        raise ValueError('Read-only measurement inputs changed')
    result = measurements(output, lookup, contract)
    save(directory / 'host_evaluation.json', result)
    return result


def evaluate(code, contract, moving, fixed, exported, directory, runner=sandbox):
    contract = definition(contract)
    examples = cases(moving, fixed, exported, contract)
    batches = [measure_batch(code, contract, examples, directory / ('batch_%d' % index), runner) for index in range(2)]
    repeatability = compare_repeatability(batches[0], batches[1])
    deterministic = repeatability['passed']
    positive = all(value['passed'] for batch in batches for label in ('selected', 'exported') for value in batch[label].values())
    controls = {example['id']: all(not batch[example['id']][key]['passed'] for batch in batches
        for key in example['violates']) for example in contract['counterexamples']}
    result = dict(passed=bool(positive and deterministic and all(controls.values())),
        current_and_exported_pass=positive, targeted_controls=controls,
        deterministic_and_frame_invariant=bool(deterministic), repeatability=repeatability, measurements=batches[0],
        repeat_measurements=batches[1], execution_count=2, algorithm_independently_proven=False,
        limitation='Agent-authored measurements rerun in isolation, not proof of complete mechanical semantics; global goal coverage review required.')
    save(directory / 'evaluation.json', result)
    return result


def assembly_inputs(root, record):
    from adapters import load_A, validate_pose
    bound = record['basis']
    for path, checksum in ((REPAIRED, bound['A_sha256']), (SCALE, bound['scale_sha256']),
                           (CANDIDATES, bound['candidates_sha256'])):
        if digest(root / path) != checksum:
            raise ValueError('Assembly inputs differ from the registered acceptance method: ' + path)
    verify(root / 'inputs', bound['B_files'])
    results = read(root / 'outputs/stage_assembly/results.json')
    chosen = results['selected']
    rotation, translation = validate_pose(chosen['A_to_B_R'], chosen['A_to_B_t_mm'])
    moving, unused = load_A(root, repaired=True)
    moving.vertices = moving.vertices @ rotation.T + translation
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    path = root / 'outputs/stage_assembly/assembly.glb'
    scene = trimesh.load(path, force='scene', process=False)
    if set(scene.graph.nodes_geometry) != {'A', 'B'}:
        raise ValueError('Authored acceptance requires actual exported A and B nodes')
    exported = {}
    for node in ('A', 'B'):
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        mesh.apply_scale(1000)
        exported[node] = mesh
    return moving, fixed, exported


def output_binding(root):
    names = (REPAIRED, SCALE, CANDIDATES, 'inputs/B_full.ply',
             'outputs/stage_assembly/assembly.glb', 'outputs/stage_assembly/results.json')
    return {name: digest(root / name) for name in names}


def run(root, record, contract, code, directory):
    moving, fixed, exported = assembly_inputs(root, record)
    result = evaluate(code, contract, moving, fixed, exported, directory)
    result.update(method_id=record['id'], method_version=record['method_version'],
        basis=copy.deepcopy(record['basis']), output_binding=output_binding(root))
    return result
