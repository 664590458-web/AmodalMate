from contextlib import contextmanager
import copy
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import trimesh

from common import digest, manifest, object_hash, read, save, verify
import assembly_compute_v1 as compute
import authored_acceptance_executor_v1 as executor


POLICY = 'acceptance_reuse_v1'
ARTIFACTS = ('results.json', 'search_checkpoint.json', 'assembly.glb')


def preflight(root, proposals, definition, code, directory, runner=executor.sandbox):
    from adapters import load_A, validate_pose
    started = time.monotonic()
    report = dict(passed=False, geometry_acceptance=False, scope='single_proposed_pose_two_blind_frames')
    directory.mkdir(parents=True, exist_ok=True)
    try:
        compile(code, '<acceptance_preflight>', 'exec')
        if len(proposals) != 1:
            report.update(passed=True, scope='syntax_only_multiple_poses', execution_count=0,
                reason='Do not reject an unselected pose before the original geometry search chooses a candidate')
            return
        moving, unused = load_A(root, repaired=True)
        rotation, translation = validate_pose(proposals[0]['A_to_B_R'], proposals[0]['A_to_B_t_mm'])
        moving.vertices = moving.vertices @ rotation.T + translation
        fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
        examples = [dict(label='preflight', A=moving, B=fixed)]
        with tempfile.TemporaryDirectory(prefix='measure_', dir=directory) as scratch:
            batches = [executor.measure_batch(code, definition, examples,
                Path(scratch) / ('batch_%d' % index), runner) for index in range(2)]
            for key, value in batches[0]['preflight'].items():
                repeated = batches[1]['preflight'][key]
                if not (np.isclose(value['value'], repeated['value'], rtol=1e-7, atol=1e-8)
                        and value['A_faces'] == repeated['A_faces']
                        and value['B_faces'] == repeated['B_faces']
                        and value['passed'] == repeated['passed']):
                    raise ValueError('Acceptance preflight is not frame invariant: ' + key)
            report.update(passed=True, measurements=batches, execution_count=2)
    except Exception as error:
        report.update(error_type=type(error).__name__, reason=str(error)[:1800])
        raise
    finally:
        report['seconds'] = time.monotonic() - started
        save(directory / 'report.json', report)


def binding(root, proposals, runtime):
    from adapters import validate_pose
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    identities = {row['id'] for row in frozen['candidates']}
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= 128:
        raise ValueError('Expected 1..128 current candidate poses')
    for pose in proposals:
        if (not isinstance(pose, dict) or set(pose) != {'candidate_id', 'A_to_B_R', 'A_to_B_t_mm'}
                or pose['candidate_id'] not in identities):
            raise ValueError('Poses must reference a current candidate')
        validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
    return dict(schema=POLICY, inputs=compute.input_basis(root), all_inputs=manifest(root / 'inputs'),
        proposals=copy.deepcopy(proposals), runtime=runtime)


def restore(entry, expected, root):
    metadata = read(entry / 'entry.json')
    if metadata['basis'] != expected or set(metadata['files']) != set(ARTIFACTS):
        raise ValueError('Cached assembly basis or artifact list changed')
    for name in ARTIFACTS:
        if (entry / name).is_symlink():
            raise ValueError('Cached assembly artifact cannot be a symlink')
    verify(entry, metadata['files'])
    result = read(entry / 'results.json')
    if result.get('passed') is not True or 'authored_acceptance' in result:
        raise ValueError('Only successful base geometry checks may be reused')
    checkpoint = read(entry / 'search_checkpoint.json')
    if checkpoint['basis'] != expected['inputs'] or checkpoint['proposals'] != expected['proposals']:
        raise ValueError('Cached search checkpoint differs from its binding')
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            shutil.copyfile(entry / name, temporary_path)
            os.replace(temporary_path, output / name)
        finally:
            temporary_path.unlink(missing_ok=True)
    for row in result['candidates']:
        row['assembly'] = str(output / 'assembly.glb')
    save(output / 'results.json', result)
    return result


def publish(cache, expected, root):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / object_hash(expected)
    if target.exists():
        return
    staging = Path(tempfile.mkdtemp(prefix='.publishing_', dir=cache))
    try:
        output = root / 'outputs/stage_assembly'
        for name in ARTIFACTS:
            if name.endswith('.glb'):
                os.link(output / name, staging / name)
            else:
                shutil.copyfile(output / name, staging / name)
        save(staging / 'entry.json', dict(basis=expected,
            files={name: digest(staging / name) for name in ARTIFACTS},
            source_root=str(root), base_geometry_only=True))
        os.rename(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def assemble(root, proposals, settings, original=compute.assemble):
    started = time.monotonic()
    runtime = settings['reuse_runtime']
    expected = binding(root, proposals, runtime)
    directory = Path(settings['reuse_attempt'])
    cache = Path(settings['reuse_cache'])
    report = dict(cache_hit=False, base_geometry_only=True, fresh_acceptance_required=True,
        key=object_hash(expected), new_geometric_evidence=False)
    try:
        acceptance = settings.get('acceptance_preflight')
        if acceptance:
            preflight(root, proposals, acceptance['definition'], acceptance['code'], directory / 'acceptance_preflight')
        entry = cache / report['key']
        if entry.exists():
            try:
                if entry.is_symlink():
                    raise ValueError('Cache entry cannot be a symlink')
                result = restore(entry, expected, root)
                report.update(cache_hit=True, source_root=read(entry / 'entry.json')['source_root'])
                return result
            except (ValueError, KeyError, OSError, TypeError) as error:
                report['cache_miss_reason'] = str(error)[:1200]
        (root / 'outputs/stage_assembly/assembly.glb').unlink(missing_ok=True)
        result = original(root, proposals)
        report['new_geometric_evidence'] = True
        if result['passed']:
            try:
                publish(cache, expected, root)
                report['cache_published'] = True
            except OSError as error:
                report.update(cache_published=False, cache_write_error=str(error)[:1200])
        return result
    finally:
        report['seconds'] = time.monotonic() - started
        save(directory / 'assembly_reuse.json', report)


@contextmanager
def scope(context):
    settings = context['settings']
    with compute.assembly_scope(context) as preparation:
        previous = compute.autonomous.assemble
        try:
            compute.autonomous.assemble = lambda root, proposals: assemble(root, proposals, settings)
            yield preparation
        finally:
            compute.autonomous.assemble = previous
