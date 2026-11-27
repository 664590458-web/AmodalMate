import sys
from itertools import product

from common import PROJECT, SUP, digest, load, object_hash, read, save

sys.path.insert(0, str(SUP / 'ball_socket_mm_v1'))
sys.path.insert(0, str(PROJECT / 'vendor/python'))
import numpy as np
import trimesh
from mating import assemble as sphere_assemble, candidates as sphere_candidates, default_repair as sphere_repair
from mating import load_A, load_B, validate_pose
from containment_geometry import air_interval, mesh_from, solid, structural_frame
from regions import change_check

channel = load('four_channel_geometry', SUP / 'drawer_housing_v1/channel_assembly_v1/channel_geometry.py')


def model_hash(root):
    return object_hash([digest(root / 'outputs/solid_repair_final/raw.npz'),
        read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')])


def channel_candidates(root, proposals=None):
    housing, scale = load_A(root)
    basis = structural_frame(housing)
    coordinates = housing.vertices @ basis
    bounds = np.array([coordinates.min(0), coordinates.max(0)])
    extent = np.ptp(bounds, axis=0)
    triangles = coordinates[housing.faces]
    accepted = []
    seeds = [bounds.mean(0)] + [bounds.mean(0) + np.asarray(offset) * extent * .12
        for offset in product((-1, 0, 1), repeat=3) if any(offset)]
    if proposals is not None:
        if not isinstance(proposals, list) or not 1 <= len(proposals) <= 32:
            raise ValueError('One to 32 A-supported seed proposals required')
        seeds = [np.asarray(proposal['seed_mm']) @ basis for proposal in proposals]
    for seed in seeds:
        intervals = [air_interval(triangles, seed, axis, bounds) for axis in range(3)]
        if any(interval is None for interval in intervals):
            continue
        walls = np.asarray([interval['walls'] for interval in intervals])
        axes = np.where(~walls.any(axis=1))[0]
        if walls.sum() != 4 or len(axes) != 1:
            continue
        axis = int(axes[0])
        limits = np.asarray([interval['interval'] for interval in intervals]).T
        if np.any(np.ptp(limits, axis=0) <= .05 * extent):
            continue
        supports = []
        for direction in range(3):
            transverse = [index for index in range(3) if index != direction]
            for first, second in product((-.12, 0, .12), repeat=2):
                query = seed.copy()
                query[transverse] += np.array([first, second]) * np.ptp(limits, axis=0)[transverse]
                interval = air_interval(triangles, query, direction, bounds)
                supports.append(interval is not None and interval['walls'] == intervals[direction]['walls']
                    and np.all(np.abs(np.asarray(interval['interval']) - limits[:, direction]) <= .06 * extent[direction]))
        if np.mean(supports) < .9:
            continue
        if any(np.linalg.norm((limits.mean(0) - np.asarray(item['bounds_mm']).mean(0)) / extent) < .06 for item in accepted):
            continue
        accepted.append(dict(id='channel_%02d' % len(accepted), bounds_mm=limits.tolist(),
            frame=basis.tolist(), opening_axis=axis, supported_wall_directions=4,
            minimum_engagement_fraction=.5, local_support_verified=True,
            B_used_for_location=False, GT_used=False, support_fraction=float(np.mean(supports)),
            evidence='A-only free-space parity and 27 neighboring wall-support probes'))
        if len(accepted) == 4:
            break
    result = dict(candidates=accepted, A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
        scale_mm_per_native_unit=scale, B_used=False, GT_used=False)
    save(root / 'outputs/agent_frozen/candidates.json', result)
    return result


def inspect_b(root, attachment_type):
    if attachment_type == 'spherical_socket_ball':
        mesh, feature = load_B(root)
        return dict(feature=feature, bounds_mm=mesh.bounds.tolist(), volume_mm3=float(mesh.volume))
    mesh = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    solid(mesh)
    if attachment_type == 'rectangular_block_in_fixed_recess':
        from tools.rectangular_recess import locate_recesses
        return dict(bounds_mm=mesh.bounds.tolist(), volume_mm3=float(mesh.volume), recesses=locate_recesses(mesh),
            geometry_source='Complete B only; no GT assembly information')
    return dict(bounds_mm=mesh.bounds.tolist(), volume_mm3=float(mesh.volume),
        structural_frame=structural_frame(mesh).tolist())


def repair(root, attachment_type, region, operation='identity', proposal=None):
    original, scale = load_A(root)
    output = root / 'outputs/stage_repair'
    output.mkdir(parents=True, exist_ok=True)
    if proposal is not None:
        arrays = np.load(proposal, allow_pickle=False)
        modified = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
        modified.apply_scale(scale)
        solid(modified)
    elif operation == 'identity':
        modified = original.copy()
    elif operation == 'legacy_sphere_cavity' and attachment_type == 'spherical_socket_ball':
        sphere_repair(root)
        modified, _ = load_A(root, repaired=True)
    else:
        raise ValueError('Unsupported repair operation; propose a sandbox method, not a fabricated pass')
    result = change_check(original, modified, region, model_hash(root))
    np.savez_compressed(output / 'repaired.npz', vertices=modified.vertices / scale, faces=modified.faces)
    modified.export(output / 'A_repaired.ply')
    result.update(B_modified=False, global_scale_changed=False,
        candidates=[dict(id='repair', A_model=str(output / 'A_repaired.ply'))])
    save(output / 'results.json', result)
    return result


def channel_assemble(root, proposals=None):
    housing, scale = load_A(root, repaired=True)
    mating = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    solid(mating)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    records, successes = [], []
    for candidate in frozen:
        basis = np.asarray(candidate['frame'])
        local_housing = housing.copy()
        local_housing.vertices = housing.vertices @ basis
        if proposals is None:
            trial = channel.search(local_housing, mating, candidate, max_exact=96)
            rows = trial['records']
            for row in rows:
                if 'A_to_B_R' in row:
                    row['A_to_B_R'] = (np.asarray(row['A_to_B_R']) @ basis.T).tolist()
        else:
            rows = []
            evaluator = channel.Evaluator(local_housing, mating, candidate)
            selected = [pose for pose in proposals if pose['candidate_id'] == candidate['id']]
            if len(selected) > 312:
                raise ValueError('Too many poses')
            for pose in selected:
                rotation, translation = validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
                rows.append(dict(pose, **evaluator.evaluate(rotation @ basis, translation)))
        for row in rows:
            row['candidate_id'] = candidate['id']
        records += rows
        successes += [row for row in rows if row.get('static_pass')]
        save(output / 'search_progress.json', dict(records=records, successes=len(successes)))
    result = dict(passed=False, all_records=records, feasible_poses=successes, candidates=[],
        B_modified=False, GT_used=False, path_checked=False, fit_type='static_containment_not_snug_contact')
    if successes:
        def fit_rank(row):
            candidate = next(item for item in frozen if item['id'] == row['candidate_id'])
            transverse = [index for index in range(3) if index != candidate['opening_axis']]
            span = np.ptp(np.asarray(candidate['bounds_mm']), axis=0)[transverse]
            clearances = np.asarray(row['transverse_clearances_mm'])
            return (float(np.sum(clearances / span)), -row['engagement_mm'])
        successes.sort(key=fit_rank)
        chosen = successes[0]
        rotation, translation = validate_pose(chosen['A_to_B_R'], chosen['A_to_B_t_mm'])
        transform = np.eye(4)
        transform[:3, :3] = rotation * .001
        transform[:3, 3] = translation * .001
        scene = trimesh.Scene()
        scene.add_geometry(housing, node_name='A', geom_name='A', transform=transform)
        scene.add_geometry(mating, node_name='B', geom_name='B', transform=np.diag([.001, .001, .001, 1.]))
        scene.export(output / 'assembly.glb')
        reloaded = trimesh.load(output / 'assembly.glb', force='scene', process=False)
        parts = {}
        for node in reloaded.graph.nodes_geometry:
            matrix, name = reloaded.graph[node]
            mesh = reloaded.geometry[name].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            parts[node] = mesh
        candidate = next(row for row in frozen if row['id'] == chosen['candidate_id'])
        basis = np.asarray(candidate['frame'])
        local_housing = parts['A'].copy()
        local_housing.vertices = (local_housing.vertices - translation) @ rotation @ basis
        check = channel.Evaluator(local_housing, parts['B'], candidate).evaluate(rotation @ basis, translation)
        check.update(B_vertex_error_mm=float(np.max(np.abs(parts['B'].vertices - mating.vertices))),
            B_faces_unchanged=bool(np.array_equal(parts['B'].faces, mating.faces)))
        result.update(passed=bool(check['static_pass'] and check['B_vertex_error_mm'] <= .001 and check['B_faces_unchanged']),
            selected=chosen, export_validation=check,
            candidates=[dict(id=chosen['candidate_id'], assembly=str(output / 'assembly.glb'))])
    save(output / 'results.json', result)
    return result


def candidates(root, attachment_type, proposals=None):
    if attachment_type == 'orthogonal_corner_frame_plate':
        from tools.corner_frame import candidates as corner_candidates
        return corner_candidates(root, proposals)
    if attachment_type == 'rectangular_block_in_fixed_recess':
        from tools.rectangular_recess import block_candidates
        if proposals is not None:
            raise ValueError('Use current A-only block detector; no arbitrary candidate geometry override')
        mesh, scale = load_A(root)
        result = dict(candidates=block_candidates(mesh), A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
            scale_mm_per_native_unit=scale, B_used=False, GT_used=False)
        save(root / 'outputs/agent_frozen/candidates.json', result)
        return result
    if attachment_type == 'spherical_socket_ball':
        return sphere_candidates(root, proposals)
    if attachment_type == 'rectangular_through_channel':
        return channel_candidates(root, proposals)
    raise ValueError('No trusted adapter for this attachment type')


def assemble(root, attachment_type, proposals=None, acceptance_profile=None):
    from autonomous import assemble as generic_assemble, uses_generic
    if uses_generic(attachment_type, root=root):
        return generic_assemble(root, proposals)
    if attachment_type == 'orthogonal_corner_frame_plate':
        from tools.corner_frame import assemble as corner_assemble
        return corner_assemble(root, acceptance_profile, proposals)
    if attachment_type == 'rectangular_block_in_fixed_recess':
        from tools.rectangular_recess import assemble as recess_assemble
        return recess_assemble(root, acceptance_profile, proposals)
    if attachment_type == 'spherical_socket_ball':
        from tools.sphere_search import assemble as cached_sphere_assemble
        return cached_sphere_assemble(root, proposals)
    if attachment_type == 'rectangular_through_channel':
        return channel_assemble(root, proposals)
    raise ValueError('No trusted fit validator; collision alone is not assembly')
