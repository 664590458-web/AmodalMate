import sys

import numpy as np
import trimesh

from config import SUP, digest, read, save

sys.path.append(str(SUP / 'drawer_housing_v1'))
from containment_geometry import axis_hits, solid, structural_frame
sys.path.append(str(SUP / 'drawer_housing_v1/channel_assembly_v1'))
from channel_geometry import engagement, propose


def load_A(root, repaired=False):
    source = root / ('outputs/stage_repair/repaired.npz' if repaired else 'outputs/solid_repair_final/raw.npz')
    arrays = np.load(source, allow_pickle=False)
    mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    mesh.apply_scale(scale)
    if not mesh.is_volume or np.any(mesh.area_faces <= 0):
        raise ValueError('Closed nondegenerate positive-volume A required')
    return mesh, scale


class Rays:
    def __init__(self, mesh, frame):
        coordinates = mesh.vertices @ frame
        self.triangles = coordinates[mesh.faces]
        self.minimum = self.triangles.min(1)
        self.maximum = self.triangles.max(1)
        self.bounds = np.array([coordinates.min(0), coordinates.max(0)])

    def hits(self, seed, axis):
        other = [index for index in range(3) if index != axis]
        selected = np.all(self.minimum[:, other] <= seed[other] + 1e-9, axis=1)
        selected &= np.all(self.maximum[:, other] >= seed[other] - 1e-9, axis=1)
        return axis_hits(self.triangles[selected], seed, axis)

    def interval(self, seed, axis):
        hits = self.hits(seed, axis)
        if np.any(np.abs(hits - seed[axis]) < 1e-6) or np.count_nonzero(hits < seed[axis]) % 2:
            return None
        below, above = hits[hits < seed[axis]], hits[hits > seed[axis]]
        return dict(interval=[float(below[-1]) if len(below) else float(self.bounds[0, axis]),
            float(above[0]) if len(above) else float(self.bounds[1, axis])], walls=[bool(len(below)), bool(len(above))])


def certify(mesh, frame, seed, identity):
    frame, seed = np.asarray(frame, dtype=float), np.asarray(seed, dtype=float)
    if frame.shape != (3, 3) or seed.shape != (3,) or not np.isfinite(frame).all() or not np.isfinite(seed).all():
        raise ValueError('Invalid A frame or local seed')
    if not np.allclose(frame.T @ frame, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(frame), 1., atol=1e-6):
        raise ValueError('Candidate frame must be proper rigid')
    rays = Rays(mesh, frame)
    intervals = [rays.interval(seed, axis) for axis in range(3)]
    if any(item is None for item in intervals):
        return None
    walls = np.array([item['walls'] for item in intervals])
    limits = np.array([item['interval'] for item in intervals]).T
    extent = np.ptp(rays.bounds, axis=0)
    if walls.sum() not in (4, 5) or np.any(np.ptp(limits, axis=0) <= .02 * extent):
        return None
    open_axes = np.where(~walls.all(1))[0]
    if len(open_axes) != 1:
        return None
    axis = int(open_axes[0])
    support = []
    for direction in range(3):
        other = [index for index in range(3) if index != direction]
        for horizontal in (-.12, 0., .12):
            for vertical in (-.12, 0., .12):
                query = seed.copy()
                query[other] += np.array([horizontal, vertical]) * np.ptp(limits, axis=0)[other]
                measured = rays.interval(query, direction)
                support.append(measured is not None and measured['walls'] == intervals[direction]['walls']
                    and np.all(np.abs(np.asarray(measured['interval']) - limits[:, direction]) <= .06 * extent[direction]))
    if np.mean(support) < .9:
        return None
    expanded = np.array([np.maximum(rays.bounds[0], limits[0] - .1 * extent),
        np.minimum(rays.bounds[1], limits[1] + .1 * extent)])
    return dict(id=identity, frame=frame.tolist(), seed_local_mm=seed.tolist(),
        bounds_mm=limits.tolist(), edit_bounds_local_mm=expanded.tolist(), opening_axis=axis,
        supported_wall_directions=int(walls.sum()), supported_sides=walls.tolist(),
        wall_support_fraction=float(np.mean(support)), minimum_engagement_fraction=.5,
        local_support_verified=True, B_used_for_location=False, GT_used=False,
        nominal_box_is_not_continuously_clear_proof=True)


def candidates(root, proposals=None):
    mesh, scale = load_A(root)
    if proposals is None:
        frame = structural_frame(mesh)
        coordinates = mesh.vertices @ frame
        center = (coordinates.min(0) + coordinates.max(0)) / 2
        extent = np.ptp(coordinates, axis=0)
        proposals = [dict(frame=frame.tolist(), seed_local_mm=center.tolist())]
        for fraction in (-.35, -.2, .2, .35):
            for axis in range(3):
                seed = center.copy()
                seed[axis] += fraction * extent[axis]
                proposals.append(dict(frame=frame.tolist(), seed_local_mm=seed.tolist()))
    if not isinstance(proposals, list) or len(proposals) > 32:
        raise ValueError('At most 32 A-only seed proposals')
    accepted = []
    for proposal in proposals:
        candidate = certify(mesh, proposal['frame'], proposal['seed_local_mm'], 'cavity_%02d' % len(accepted))
        if candidate is None:
            continue
        if any(np.allclose(candidate['frame'], item['frame'], atol=1e-4)
            and np.allclose(candidate['bounds_mm'], item['bounds_mm'], atol=.02 * mesh.extents.max()) for item in accepted):
            continue
        accepted.append(candidate)
        if len(accepted) == 4:
            break
    destination = root / 'outputs/agent_frozen'
    destination.mkdir(parents=True, exist_ok=True)
    result = dict(candidates=accepted, A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
        scale_mm_per_native_unit=scale, B_used=False, GT_used=False,
        method='A-only wall-normal frame, free-space ray parity, surrounding wall support; no GT target/pose')
    save(destination / 'candidates.json', result, replace=True)
    return result


def repair_check(root):
    original, scale = load_A(root)
    modified, _ = load_A(root, repaired=True)
    original_solid, modified_solid = solid(original), solid(modified)
    removed, added = original_solid - modified_solid, modified_solid - original_solid
    changed = removed + added
    volume = 0. if changed.is_empty() else abs(float(changed.volume()))
    allowed = None
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    for candidate in frozen['candidates']:
        region = solid(trimesh.creation.box(bounds=np.asarray(candidate['edit_bounds_local_mm'])))
        region = region.transform(np.column_stack([np.asarray(candidate['frame']), np.zeros(3)]))
        allowed = region if allowed is None else allowed + region
    outside = changed if allowed is None else changed - allowed
    outside_volume = 0. if outside.is_empty() else abs(float(outside.volume()))
    return dict(passed=volume <= .05 * original.volume and outside_volume <= 1e-6,
        changed_material_mm3=volume, changed_fraction=float(volume / original.volume),
        outside_frozen_edit_region_mm3=outside_volume, maximum_changed_fraction=.05,
        A_global_scale_changed=False, B_modified=False, no_edit=volume <= 1e-6, candidates=[])


def evaluate(model, mating, candidate, rotation, translation):
    points = (mating.vertices - translation) @ rotation
    report = engagement(points, mating.edges_unique, candidate)
    mating_local = solid(mating).transform(np.column_stack([rotation.T, -rotation.T @ translation]))
    intersection = model ^ mating_local
    overlap = 0. if intersection.is_empty() else abs(float(intersection.volume()))
    region = solid(trimesh.creation.box(bounds=np.asarray(candidate['bounds_mm'])))
    material = mating_local ^ region
    volume = 0. if material.is_empty() else abs(float(material.volume()))
    report.update(full_B_overlap_mm3=overlap, B_material_in_channel_mm3=volume,
        full_B_collision_pass=overlap <= 1e-6)
    report['static_pass'] = bool(report['engagement_pass'] and report['transverse_envelope_pass']
        and overlap <= 1e-6 and volume > 1e-6 and candidate['supported_wall_directions'] in (4, 5))
    return report


def fit_rank(record, candidate):
    clearances = np.asarray(record['transverse_clearances_mm'])
    axes = [axis for axis in range(3) if axis != candidate['opening_axis']]
    extent = np.ptp(np.asarray(candidate['bounds_mm']), axis=0)[axes]
    return float(np.max(clearances.sum(0) / extent)), -record['engagement_mm']


def assemble(root, proposed_poses=None):
    housing, scale = load_A(root, repaired=True)
    mating = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    solid(mating)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    records, successes = [], []
    for candidate in frozen['candidates']:
        frame = np.asarray(candidate['frame'])
        local_housing = housing.copy()
        local_housing.vertices = housing.vertices @ frame
        model = solid(local_housing)
        poses = propose(mating, candidate) if proposed_poses is None else [pose for pose in proposed_poses if pose['candidate_id'] == candidate['id']]
        if len(poses) > 1080:
            raise ValueError('At most 1080 poses per candidate')
        eligible = []
        for pose in poses:
            rotation, translation = np.asarray(pose['A_to_B_R'], dtype=float), np.asarray(pose['A_to_B_t_mm'], dtype=float)
            if rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                raise ValueError('Invalid pose')
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6):
                raise ValueError('Only A rigid poses, not scale fitting')
            screening = engagement((mating.vertices - translation) @ rotation, mating.edges_unique, candidate)
            record = dict(pose, **screening, candidate_id=candidate['id'])
            record['status'] = 'screen_rejected'
            records.append(record)
            if screening['engagement_pass'] and screening['transverse_envelope_pass']:
                eligible.append(record)
        eligible.sort(key=lambda record: (fit_rank(record, candidate),
            sum(abs(value) for value in record.get('lateral_fraction', [0., 0.])), record.get('depth_index', 0)))
        counts, passed_orientations = {}, set()
        for record in eligible:
            orientation = record.get('orientation', tuple(np.ravel(record['A_to_B_R'])))
            if orientation in passed_orientations or counts.get(orientation, 0) >= 4:
                record['status'] = 'not_exactly_tested'
                continue
            result = evaluate(model, mating, candidate, np.asarray(record['A_to_B_R']), np.asarray(record['A_to_B_t_mm']))
            record.update(result, status='exact_evaluated')
            counts[orientation] = counts.get(orientation, 0) + 1
            if result['static_pass']:
                passed_orientations.add(orientation)
                record['A_native_to_B_R'] = (np.asarray(record['A_to_B_R']) @ frame.T).tolist()
                successes.append(record)
            if sum(counts.values()) >= 96:
                break
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    table = {candidate['id']: candidate for candidate in frozen['candidates']}
    successes.sort(key=lambda record: fit_rank(record, table[record['candidate_id']]))
    result = dict(passed=False, candidates=[], all_records=records, feasible_poses=successes,
        B_modified=False, GT_used=False, path_checked=False, unique_GT_pose_certified=False,
        contact_or_lock_certified=False, interpretation='Static contained engagement only; preserve symmetry and report clearances.')
    if successes:
        chosen = successes[0]
        rotation, translation = np.asarray(chosen['A_native_to_B_R']), np.asarray(chosen['A_to_B_t_mm'])
        native = np.load(root / 'outputs/stage_repair/repaired.npz', allow_pickle=False)
        export_A = trimesh.Trimesh(native['vertices'], native['faces'], process=False)
        export_A.visual = trimesh.visual.ColorVisuals(export_A, vertex_colors=[236, 142, 42, 255])
        export_B = mating.copy()
        export_B.visual = trimesh.visual.ColorVisuals(export_B, vertex_colors=[43, 133, 213, 255])
        transform = np.eye(4)
        transform[:3, :3] = rotation * scale * .001
        transform[:3, 3] = translation * .001
        scene = trimesh.Scene()
        scene.add_geometry(export_A, node_name='A', geom_name='A', transform=transform)
        scene.add_geometry(export_B, node_name='B', geom_name='B', transform=np.diag([.001, .001, .001, 1.]))
        scene.export(output / 'assembly.glb')
        loaded = trimesh.load(output / 'assembly.glb', force='scene', process=False)
        parts = {}
        for node in loaded.graph.nodes_geometry:
            matrix, name = loaded.graph[node]
            mesh = loaded.geometry[name].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            parts[node] = mesh
        candidate = table[chosen['candidate_id']]
        frame = np.asarray(candidate['frame'])
        parts['A'].vertices = ((parts['A'].vertices - translation) @ rotation) @ frame
        recheck = evaluate(solid(parts['A']), parts['B'], candidate,
            np.asarray(chosen['A_to_B_R']), translation)
        error = float(np.max(np.abs(parts['B'].vertices - mating.vertices)))
        recheck.update(B_vertex_quantization_error_mm=error, B_faces_unchanged=bool(np.array_equal(parts['B'].faces, mating.faces)))
        result.update(passed=bool(recheck['static_pass'] and error <= .001 and recheck['B_faces_unchanged']),
            selected=chosen, export_validation=recheck,
            candidates=[dict(id=chosen['candidate_id'], assembly=str(output / 'assembly.glb'))])
    save(output / 'results.json', result, replace=True)
    return result
