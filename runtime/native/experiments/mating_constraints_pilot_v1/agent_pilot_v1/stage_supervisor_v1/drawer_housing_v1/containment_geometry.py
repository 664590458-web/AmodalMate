from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'vendor/python'))
import manifold3d


def solid(mesh):
    if not mesh.is_volume:
        raise ValueError('A closed, consistently oriented positive-volume mesh is required')
    result = manifold3d.Manifold(manifold3d.Mesh64(
        np.array(mesh.vertices, dtype=np.float64, order='C', copy=True),
        np.array(mesh.faces, dtype=np.uint64, order='C', copy=True)))
    if result.status() != manifold3d.Error.NoError:
        raise ValueError('Manifold construction rejected the mesh')
    return result


def mesh_from(value):
    arrays = value.to_mesh64()
    return trimesh.Trimesh(arrays.vert_properties[:, :3], arrays.tri_verts, process=False)


def structural_frame(mesh):
    normals = np.asarray(mesh.face_normals)
    covariance = normals.T @ (normals * mesh.area_faces[:, None])
    eigenvalues, frame = np.linalg.eigh(covariance)
    if eigenvalues.min() <= eigenvalues.max() * 1e-8:
        raise ValueError('Insufficient independent wall-normal support')
    if np.linalg.det(frame) < 0:
        frame[:, 0] *= -1
    return frame


def axis_hits(triangles, seed, axis):
    first, second = [index for index in range(3) if index != axis]
    edge_one = triangles[:, 1] - triangles[:, 0]
    edge_two = triangles[:, 2] - triangles[:, 0]
    delta = seed - triangles[:, 0]
    determinant = edge_one[:, first] * edge_two[:, second] - edge_one[:, second] * edge_two[:, first]
    valid = np.abs(determinant) > 1e-12
    fraction_one = np.zeros(len(triangles))
    fraction_two = np.zeros(len(triangles))
    fraction_one[valid] = (delta[valid, first] * edge_two[valid, second] - delta[valid, second] * edge_two[valid, first]) / determinant[valid]
    fraction_two[valid] = (edge_one[valid, first] * delta[valid, second] - edge_one[valid, second] * delta[valid, first]) / determinant[valid]
    valid &= (fraction_one >= -1e-9) & (fraction_two >= -1e-9) & (fraction_one + fraction_two <= 1 + 1e-9)
    values = np.sort(triangles[valid, 0, axis] + fraction_one[valid] * edge_one[valid, axis] + fraction_two[valid] * edge_two[valid, axis])
    return values[np.r_[True, np.diff(values) > 1e-7]] if len(values) else values


def air_interval(triangles, seed, axis, bounds):
    hits = axis_hits(triangles, seed, axis)
    if np.any(np.abs(hits - seed[axis]) < 1e-6) or np.count_nonzero(hits < seed[axis]) % 2:
        return None
    below = hits[hits < seed[axis]]
    above = hits[hits > seed[axis]]
    lower = float(below[-1]) if len(below) else float(bounds[0, axis])
    upper = float(above[0]) if len(above) else float(bounds[1, axis])
    return dict(interval=[lower, upper], walls=[bool(len(below)), bool(len(above))])


def locate_cavities(mesh, maximum=4):
    solid(mesh)
    frame = structural_frame(mesh)
    coordinates = mesh.vertices @ frame
    bounds = np.array([coordinates.min(0), coordinates.max(0)])
    extent = bounds[1] - bounds[0]
    center = bounds.mean(0)
    triangles = coordinates[mesh.faces]
    records = []
    offsets = [np.zeros(3)] + [np.array(offset) * .12 for offset in product((-1, 0, 1), repeat=3) if any(offset)]
    for offset in offsets:
        seed = center + offset * extent
        intervals = [air_interval(triangles, seed, axis, bounds) for axis in range(3)]
        if any(interval is None for interval in intervals):
            continue
        limits = np.array([interval['interval'] for interval in intervals]).T
        walls = np.array([interval['walls'] for interval in intervals])
        if walls.sum() < 5 or walls.sum() >= 6:
            continue
        opening_axis, opening_side = np.argwhere(~walls)[0]
        if np.any(limits[1] - limits[0] <= .05 * extent):
            continue
        support = []
        for axis in range(3):
            other = [index for index in range(3) if index != axis]
            for horizontal, vertical in product((-.12, 0, .12), repeat=2):
                query = seed.copy()
                query[other] += np.array([horizontal, vertical]) * (limits[1] - limits[0])[other]
                interval = air_interval(triangles, query, axis, bounds)
                support.append(interval is not None and interval['walls'] == intervals[axis]['walls']
                    and np.all(np.abs(np.asarray(interval['interval']) - limits[:, axis]) <= .06 * extent[axis]))
        support_fraction = float(np.mean(support))
        if support_fraction < .9:
            continue
        cavity_center = limits.mean(0)
        if any(np.linalg.norm((cavity_center - np.array(record['center_local_mm'])) / extent) < .06 for record in records):
            continue
        records.append(dict(id='cavity_%02d' % len(records), frame=frame.tolist(),
            bounds_local_mm=limits.tolist(), outer_bounds_local_mm=bounds.tolist(), center_local_mm=cavity_center.tolist(),
            opening_axis=int(opening_axis), opening_sign=1 if opening_side == 1 else -1,
            wall_support_fraction=support_fraction, supported_wall_directions=int(walls.sum()),
            local_support_verified=True, B_used_for_location=False, GT_used=False,
            evidence='A-only orthogonal wall-normal frame; free-space ray parity; 27 nearby wall-support rays'))
        if len(records) == maximum:
            break
    return records


def proper_axis_rotations():
    rotations = []
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, order] * np.array(signs)
            if np.linalg.det(rotation) > .5:
                rotations.append(rotation)
    return rotations


def evaluate(housing, mating, candidate, rotation, translation, collision_limit=1e-6):
    placed = housing.copy()
    placed.vertices = placed.vertices @ rotation.T + translation
    overlap = max(0., float((solid(placed) ^ solid(mating)).volume()))
    frame = np.asarray(candidate['frame'])
    mating_local = ((mating.vertices - translation) @ rotation) @ frame
    cavity = np.asarray(candidate['bounds_local_mm'])
    inside = np.all(mating_local >= cavity[0] - .001, axis=1) & np.all(mating_local <= cavity[1] + .001, axis=1)
    envelope = trimesh.creation.box(bounds=np.array([mating_local.min(0), mating_local.max(0)]))
    cavity_box = trimesh.creation.box(bounds=cavity)
    fraction = float((solid(envelope) ^ solid(cavity_box)).volume() / envelope.volume)
    clearance = np.array([mating_local.min(0) - cavity[0], cavity[1] - mating_local.max(0)])
    supported = candidate['supported_wall_directions'] == 5 and candidate['wall_support_fraction'] >= .9
    passed = overlap <= collision_limit and fraction >= .99 and bool(inside.all()) and supported
    return dict(static_pass=passed, full_B_overlap_mm3=overlap,
        B_envelope_containment_fraction=fraction, all_B_vertices_inside_frozen_cavity_box=bool(inside.all()),
        wall_support_pass=supported, cavity_clearances_mm=clearance.tolist(),
        interpretation='Static supported containment only, not snug contact, unique GT pose or insertion-path certification'), placed


def search(housing, mating, candidate):
    cavity_frame = np.asarray(candidate['frame'])
    cavity_bounds = np.asarray(candidate['bounds_local_mm'])
    cavity_extent = cavity_bounds[1] - cavity_bounds[0]
    cavity_center = cavity_bounds.mean(0)
    mating_frame = structural_frame(mating)
    mating_coordinates = mating.vertices @ mating_frame
    mating_center = (mating_coordinates.min(0) + mating_coordinates.max(0)) / 2
    records = []
    best = None
    for orientation_index, orientation in enumerate(proper_axis_rotations()):
        rotation = mating_frame @ orientation @ cavity_frame.T
        rotated_mating = (mating_coordinates - mating_center) @ orientation
        mating_extent = np.ptp(rotated_mating, axis=0)
        slack = cavity_extent - mating_extent
        if np.any(slack < -.001):
            records.append(dict(orientation=orientation_index, status='envelope_too_large', slack_mm=slack.tolist()))
            continue
        for offset in product((-.45, 0., .45), repeat=3):
            delta = np.asarray(offset) * np.maximum(slack, 0)
            translation = mating_center @ mating_frame.T - (cavity_center + delta) @ cavity_frame.T @ rotation.T
            report, placed = evaluate(housing, mating, candidate, rotation, translation)
            record = dict(report, orientation=orientation_index, offset_fraction=list(offset),
                A_to_B_R=rotation.tolist(), A_to_B_t_mm=translation.tolist())
            records.append(record)
            rank = (not report['static_pass'], report['full_B_overlap_mm3'], float(np.linalg.norm(delta)))
            if best is None or rank < best[0]:
                best = rank, record, placed
    return records, best
