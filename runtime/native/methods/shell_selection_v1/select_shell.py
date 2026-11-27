"""Conservative independent duplicate-shell selection; no hole filling or remeshing."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'vendor/python'))
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trimesh.ray.ray_pyembree import RayMeshIntersector


def basis(axis):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    horizontal = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
    horizontal /= np.linalg.norm(horizontal)
    return np.column_stack([horizontal, np.cross(axis, horizontal), axis])


def direct_crossings(mesh, seed, direction):
    distances = []
    for start in range(0, len(mesh.faces), 100000):
        triangles = mesh.vertices[mesh.faces[start:start + 100000]]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = np.cross(direction, second)
        determinant = np.einsum('ij,ij->i', first, cross)
        valid = abs(determinant) > 1e-13
        triangles, first, second, cross, determinant = triangles[valid], first[valid], second[valid], cross[valid], determinant[valid]
        offset = seed - triangles[:, 0]
        coord_first = np.einsum('ij,ij->i', offset, cross) / determinant
        intermediate = np.cross(offset, first)
        coord_second = intermediate @ direction / determinant
        length = np.einsum('ij,ij->i', second, intermediate) / determinant
        valid = (coord_first >= -1e-8) & (coord_second >= -1e-8) & (coord_first + coord_second <= 1 + 1e-8) & (length >= 0)
        distances.extend(length[valid].tolist())
    distances = np.sort(distances)
    return distances[np.r_[True, np.diff(distances) > 1e-6]] if len(distances) else distances


def surface_distances(mesh, points):
    triangles = mesh.triangles
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    center_tree = cKDTree(centers)
    upper_bounds = cKDTree(mesh.vertices).query(points)[0]
    distances = []
    for point, upper in zip(points, upper_bounds):
        candidates = np.asarray(center_tree.query_ball_point(point, upper + radii.max() + 1e-12), dtype=int)
        candidates = candidates[np.linalg.norm(centers[candidates] - point, axis=1) <= upper + radii[candidates] + 1e-12]
        closest = trimesh.triangles.closest_point(triangles[candidates], np.broadcast_to(point, (len(candidates), 3)))
        distances.append(float(np.linalg.norm(closest - point, axis=1).min()))
    return np.asarray(distances)


def containment(outer, inner, tolerance=1e-5):
    records = {}
    intersector = RayMeshIntersector(outer)
    for name, points in [('vertices', inner.vertices), ('face_centers', inner.triangles_center)]:
        outside = []
        for start in range(0, len(points), 32768):
            outside.extend((start + np.flatnonzero(~intersector.contains_points(points[start:start + 32768]))).tolist())
        outside = np.asarray(outside, dtype=int)
        distances = surface_distances(outer, points[outside]) if len(outside) else []
        audits = []
        for index, distance in zip(outside, distances):
            counts = [len(direct_crossings(outer, points[index], direction)) for direction in np.vstack([np.eye(3), -np.eye(3)])]
            audits.append({'point_id': int(index), 'distance_mm': float(distance), 'six_direction_crossing_counts': counts,
                'resolved_inside_or_on_boundary': bool(distance <= tolerance or all(count % 2 == 1 for count in counts))})
        records[name] = {'total': len(points), 'fast_outside_count': len(outside), 'exceptions': audits,
            'passed': all(row['resolved_inside_or_on_boundary'] for row in audits)}
    records['passed'] = all(row['passed'] for row in records.values())
    return records


def exterior_visibility(mesh, labels, outer, inner, outer_id, resolution=96):
    radius = np.linalg.norm(mesh.extents)
    center = mesh.bounds.mean(axis=0)
    grid = ((np.arange(resolution) + .5) / resolution * 2 - 1) * radius
    horizontal, vertical = np.meshgrid(grid, grid)
    intersector = RayMeshIntersector(mesh)
    counts = np.zeros(2, dtype=int)
    audits = []
    for triple in itertools.product([-1, 0, 1], repeat=3):
        if triple == (0, 0, 0):
            continue
        direction = np.asarray(triple, float)
        direction /= np.linalg.norm(direction)
        frame = basis(direction)
        seeds = center - 2 * radius * direction + horizontal.ravel()[:, None] * frame[:, 0] + vertical.ravel()[:, None] * frame[:, 1]
        identifiers = intersector.intersects_first(seeds, np.broadcast_to(direction, seeds.shape))
        counts += np.bincount(labels[identifiers[identifiers >= 0]], minlength=2)
        exceptional = np.flatnonzero((identifiers >= 0) & (labels[np.maximum(identifiers, 0)] != outer_id))
        for index in exceptional:
            outer_hits = direct_crossings(outer, seeds[index], direction)
            inner_hits = direct_crossings(inner, seeds[index], direction)
            blocked = bool(len(outer_hits) and len(inner_hits) and outer_hits[0] < inner_hits[0] - 1e-5)
            audits.append({'direction': direction.tolist(), 'grid_ray': int(index), 'outer_crossings_mm': outer_hits.tolist(),
                'inner_crossings_mm': inner_hits.tolist(), 'resolved_inner_blocked': blocked})
    return {'total_rays': 26 * resolution ** 2, 'fast_component_first_hits': counts.tolist(), 'exceptions': audits,
        'passed': bool(counts[outer_id] > 0 and all(row['resolved_inner_blocked'] for row in audits))}


def ray_profiles(mesh, seeds, direction, origin):
    positions, ray_ids, face_ids = RayMeshIntersector(mesh).intersects_location(seeds, np.broadcast_to(direction, seeds.shape), multiple_hits=True)
    distances = (positions - origin) @ direction
    normals = mesh.face_normals[face_ids] @ direction
    records = []
    for index in range(len(seeds)):
        selected = np.flatnonzero(ray_ids == index)
        selected = selected[np.argsort(distances[selected])]
        selected = selected[np.r_[True, np.diff(distances[selected]) > 1e-6]] if len(selected) else selected
        crossings = distances[selected]
        records.append({'crossings_mm': crossings.tolist(), 'count': len(crossings),
            'pattern': ''.join('-' if value < -1e-5 else '+' if value > 1e-5 else '0' for value in normals[selected]),
            'midplane_supported': bool(len(crossings) == 2 and crossings[0] < 0 < crossings[1])})
    return records


def target_checks(before, after, reference):
    axis = np.asarray(reference['axis'], float)
    axis /= np.linalg.norm(axis)
    origin = np.asarray(reference['origin_mm'], float)
    radius = float(reference['radius_mm'])
    frame = basis(axis)
    angles = (np.arange(128) + .173) * 2 * np.pi / 128
    radial = np.cos(angles)[:, None] * frame[:, 0] + np.sin(angles)[:, None] * frame[:, 1]
    far = np.linalg.norm(before.extents) + np.max(abs((before.vertices - origin) @ axis))
    centers = np.concatenate([origin + factor * radius * radial for factor in [1.15, 1.4, 1.8]])
    old_profiles = ray_profiles(before, centers - far * axis, axis, origin)
    new_profiles = ray_profiles(after, centers - far * axis, axis, origin)
    aperture = np.vstack([origin, np.concatenate([origin + factor * radius * radial[::4] for factor in [.25, .5, .75]])])
    old_aperture = ray_profiles(before, aperture - far * axis, axis, origin)
    new_aperture = ray_profiles(after, aperture - far * axis, axis, origin)
    duplicates = sum(row['count'] == 4 and row['pattern'] == '--++' for row in old_profiles)
    support = sum(row['midplane_supported'] and row['pattern'] == '-+' for row in new_profiles)
    clear_before = sum(row['count'] == 0 for row in old_aperture)
    clear_after = sum(row['count'] == 0 for row in new_aperture)
    return {'duplicate_support_before': duplicates, 'single_wall_support_after': support, 'support_total': 384,
        'aperture_clear_before': clear_before, 'aperture_clear_after': clear_after, 'aperture_total': 97,
        'before_profiles': old_profiles, 'after_profiles': new_profiles,
        'passed': duplicates == 384 and support == 384 and clear_before == clear_after == 97}


def select(vertices, faces, scale, reference, visibility_resolution=96):
    model = trimesh.Trimesh(np.asarray(vertices, float) * scale, faces, process=False)
    labels = trimesh.graph.connected_component_labels(model.face_adjacency, node_count=len(faces))
    count = int(labels.max()) + 1
    result = {'status': 'abstain', 'component_count': count, 'vertex_positions_modified': False,
        'no_hole_filling_merging_remeshing': True, 'finite_checks_not_exact_global_intersection_certificate': True}
    if count != 2:
        return dict(result, reason='v1 requires exactly two disconnected shells; no facewise deletion'), None
    components = [model.submesh([np.flatnonzero(labels == identifier)], append=True, repair=False) for identifier in range(count)]
    candidates = [identifier for identifier, mesh in enumerate(components) if mesh.is_volume and
        np.all(mesh.bounds[0] <= model.bounds[0] + 1e-5) and np.all(mesh.bounds[1] >= model.bounds[1] - 1e-5)]
    if len(candidates) != 1:
        return dict(result, reason='no unique closed enclosing candidate; face count is not a selection rule'), None
    outer_id = candidates[0]
    outer, inner = components[outer_id], components[1 - outer_id]
    if not inner.is_winding_consistent or inner.volume <= 0:
        return dict(result, reason='inner winding not duplicate outward-shell pattern; possibly legitimate cavity'), None
    contained = containment(outer, inner)
    result.update(outer_component=outer_id, containment=contained)
    if not contained['passed']:
        return dict(result, reason='inner component not contained'), None
    visible = exterior_visibility(model, labels, outer, inner, outer_id, visibility_resolution)
    result['visibility'] = visible
    if not visible['passed']:
        return dict(result, reason='removed component has exterior-visible samples'), None
    checks = target_checks(model, outer, reference)
    result['target_checks'] = checks
    if not checks['passed']:
        return dict(result, reason='fixed duplicate-shell, single-wall or aperture checks failed; no threshold relaxation'), None
    face_ids = np.flatnonzero(labels == outer_id)
    vertex_ids, inverse = np.unique(np.asarray(faces)[face_ids], return_inverse=True)
    selected_vertices = np.asarray(vertices)[vertex_ids]
    selected_faces = inverse.reshape(-1, 3)
    assert np.array_equal(selected_vertices[selected_faces], np.asarray(vertices)[np.asarray(faces)[face_ids]])
    result.update(status='candidate_pending_full_interface_and_observation_validation', reason=None,
        retained_faces=len(face_ids), removed_faces=len(faces) - len(face_ids), retained_triangles_bitwise_unchanged=True,
        boundary_edges=int((np.bincount(outer.edges_unique_inverse) == 1).sum()),
        nonmanifold_edges=int((np.bincount(outer.edges_unique_inverse) > 2).sum()), is_volume=bool(outer.is_volume))
    return result, {'vertices': selected_vertices, 'faces': selected_faces, 'source_face_ids': face_ids, 'source_vertex_ids': vertex_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(PROJECT / 'experiments'):
        raise ValueError('Output must be a new directory under project experiments')
    if output.exists():
        raise FileExistsError('Never overwrite an existing experiment')
    for path in [arguments.input.resolve(), arguments.reference.resolve()]:
        if 'scoring_only' in path.parts or 'scoring' in path.parts or path.name.startswith('B_'):
            raise ValueError('B/GT inputs forbidden')
    output.mkdir(parents=True)
    arrays = np.load(arguments.input)
    reference = json.loads(arguments.reference.read_text())
    implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    scale = float(reference['fixed_scale_mm_per_model_unit'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive fixed scale required')
    result, candidate = select(arrays['vertices'], arrays['faces'], scale, reference)
    result['input_sha256'] = hashlib.sha256(arguments.input.read_bytes()).hexdigest()
    result['reference_sha256'] = hashlib.sha256(arguments.reference.read_bytes()).hexdigest()
    result['implementation_sha256'] = implementation_sha256
    result['scale_mm_per_model_unit'] = scale
    if candidate is not None:
        np.savez_compressed(output / 'outer_candidate.npz', vertices=candidate['vertices'], faces=candidate['faces'])
        np.savez_compressed(output / 'provenance.npz', source_face_ids=candidate['source_face_ids'], source_vertex_ids=candidate['source_vertex_ids'])
        exported = trimesh.Trimesh(candidate['vertices'].astype(float) * scale * .001, candidate['faces'], process=False)
        exported.export(output / 'outer_candidate.glb')
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(result['status'], result.get('reason'), flush=True)
    if candidate is None:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
