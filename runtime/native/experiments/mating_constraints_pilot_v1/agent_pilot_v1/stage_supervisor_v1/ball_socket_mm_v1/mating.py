import sys

from config import SUP, PROJECT, digest, load, read, save
from edit_policy import repair_decision

sys.path.insert(0, str(PROJECT / 'vendor/python'))
sys.path.append(str(SUP / 'drawer_housing_v1'))

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_pyembree import RayMeshIntersector
from containment_geometry import mesh_from, solid

exact_rays = load('sphere_existing_exact_rays', PROJECT / 'methods/bore_regularization_v1/repair_bore.py')


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-9:
        raise ValueError('Finite nonzero 3-vector required')
    return vector / np.linalg.norm(vector)


def frame(axis):
    axis = unit(axis)
    reference = np.eye(3)[int(np.argmin(np.abs(axis)))]
    horizontal = unit(np.cross(reference, axis))
    return np.column_stack([horizontal, np.cross(axis, horizontal), axis])


def directions(axis):
    vectors = [[0., 0., -1.]]
    for polar in (105., 125., 145., 165.):
        for azimuth in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            angle = np.deg2rad(polar)
            vectors.append([np.sin(angle) * np.cos(azimuth), np.sin(angle) * np.sin(azimuth), np.cos(angle)])
    return np.asarray(vectors) @ frame(axis).T


def ray_distances(mesh, origins, vectors):
    results = []
    for origin, vector in zip(origins, vectors):
        hits = exact_rays.ray_hits(mesh.vertices, mesh.faces, origin, np.array(vector, copy=True))
        results.append(hits[hits > 1e-7])
    return results


def support(mesh, center, radius, opening_axis, tolerance_fraction=.22):
    center, opening_axis = np.asarray(center, dtype=float), unit(opening_axis)
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid spherical proposal')
    rays = directions(opening_axis)
    results = ray_distances(mesh, np.tile(center, (len(rays) + 1, 1)), np.vstack([rays, opening_axis]))
    free_center = len(results[0]) % 2 == 0
    supported = [len(hits) >= 2 and abs(hits[0] - radius) <= tolerance_fraction * radius
        and hits[1] - hits[0] >= .02 * radius for hits in results[:-1]]
    return dict(center_free=free_center, mouth_open=len(results[-1]) == 0,
        supported_count=int(sum(supported)), ray_count=len(rays),
        radial_distances_mm=[float(hits[0]) if len(hits) else None for hits in results[:-1]],
        support_fraction=float(np.mean(supported)),
        passed=bool(free_center and len(results[-1]) == 0 and np.mean(supported) >= .85))


def fit_spheres(mesh, concave=True):
    generator = np.random.default_rng(42)
    indices = generator.choice(len(mesh.faces), min(5000, len(mesh.faces)), replace=False)
    points, normals = mesh.triangles_center[indices], mesh.face_normals[indices]
    sign = 1. if concave else -1.
    normals = normals * sign
    extent = float(mesh.extents.max())
    hypotheses = []
    for _ in range(240):
        chosen = generator.choice(len(points), 4, replace=False)
        matrix = np.column_stack([np.tile(np.eye(3), (4, 1)), -normals[chosen].reshape(-1)])
        solution, residuals, rank, singular = np.linalg.lstsq(matrix, points[chosen].reshape(-1), rcond=None)
        center, radius = solution[:3], float(solution[3])
        if rank != 4 or not .01 * extent < radius < .8 * extent:
            continue
        radial = points - center
        lengths = np.linalg.norm(radial, axis=1)
        alignment = np.sum(normals * (-radial / np.maximum(lengths[:, None], 1e-12)), axis=1)
        inliers = (np.abs(lengths - radius) < .035 * radius) & (alignment > .90)
        if inliers.sum() < max(30, .035 * len(points)):
            continue
        surface_vertices = np.unique(mesh.faces[indices[inliers]].reshape(-1))
        vertices = mesh.vertices[surface_vertices]
        matrix = np.column_stack([2 * vertices, np.ones(len(vertices))])
        solution = np.linalg.lstsq(matrix, np.sum(vertices * vertices, axis=1), rcond=None)[0]
        center = solution[:3]
        squared_radius = float(solution[3] + center @ center)
        if squared_radius <= 0:
            continue
        radius = np.sqrt(squared_radius)
        if not concave:
            for fraction in (.02, .005, .001, .0002):
                close = np.abs(np.linalg.norm(vertices - center, axis=1) - radius) < max(.00001, fraction * radius)
                if close.sum() < 30:
                    break
                refined = vertices[close]
                matrix = np.column_stack([2 * refined, np.ones(len(refined))])
                solution = np.linalg.lstsq(matrix, np.sum(refined * refined, axis=1), rcond=None)[0]
                center = solution[:3]
                radius = np.sqrt(max(0., solution[3] + center @ center))
            vertices = vertices[np.abs(np.linalg.norm(vertices - center, axis=1) - radius) < .0002 * radius]
            if len(vertices) < 30:
                continue
        residual = np.abs(np.linalg.norm(vertices - center, axis=1) - radius)
        if np.quantile(residual, .9) > .04 * radius:
            continue
        if any(np.linalg.norm(center - item['center_mm']) < .08 * radius and
            abs(radius - item['radius_mm']) < .08 * radius for item in hypotheses):
            continue
        direction = np.mean(normals[inliers], axis=0)
        if not concave:
            outside = mesh.vertices[np.linalg.norm(mesh.vertices - center, axis=1) > 1.1 * radius]
            if len(outside):
                direction = np.mean(outside - center, axis=0)
        if np.linalg.norm(direction) < .02:
            continue
        axis = unit(direction)
        proposal = dict(center_mm=center.tolist(), radius_mm=float(radius), opening_axis=axis.tolist(),
            evidence_faces=int(inliers.sum()), fit_q90_mm=float(np.quantile(residual, .9)))
        if not concave or support(mesh, center, radius, axis)['passed']:
            hypotheses.append(proposal)
        if len(hypotheses) >= 8:
            break
    return sorted(hypotheses, key=lambda item: (-item['evidence_faces'], item['fit_q90_mm']))


def load_A(root, repaired=False):
    path = root / ('outputs/stage_repair/repaired.npz' if repaired else 'outputs/solid_repair_final/raw.npz')
    arrays = np.load(path, allow_pickle=False)
    mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid frozen A scale')
    mesh.apply_scale(scale)
    solid(mesh)
    return mesh, scale


def load_B(root):
    mesh = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    solid(mesh)
    fitted = fit_spheres(mesh, concave=False)
    if not fitted:
        raise ValueError('Complete B has no supported convex spherical feature')
    return mesh, fitted[0]


def candidates(root, proposals=None):
    mesh, scale = load_A(root)
    proposals = fit_spheres(mesh) if proposals is None else proposals
    if not isinstance(proposals, list) or len(proposals) > 32:
        raise ValueError('At most 32 sphere proposals')
    accepted = []
    for proposal in proposals:
        center = np.asarray(proposal['center_mm'], dtype=float)
        radius = float(proposal['radius_mm'])
        axis = unit(proposal['opening_axis'])
        proof = support(mesh, center, radius, axis)
        if not proof['passed']:
            continue
        if any(np.linalg.norm(center - item['center_mm']) < .1 * radius for item in accepted):
            continue
        accepted.append(dict(id='sphere_%02d' % len(accepted), center_mm=center.tolist(),
            radius_mm=radius, opening_axis=axis.tolist(), edit_radius_mm=1.25 * radius,
            edit_axial_range_mm=[-1.2 * radius, .20 * radius], support=proof,
            local_support_verified=True, B_used_for_location=False, GT_used=False))
        if len(accepted) == 4:
            break
    output = root / 'outputs/agent_frozen'
    output.mkdir(parents=True, exist_ok=True)
    result = dict(candidates=accepted, A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
        scale_mm_per_native_unit=scale, B_used=False, GT_used=False, method='A-only concave sphere and finite backing rays')
    save(output / 'candidates.json', result, replace=True)
    return result


def edit_region(candidate):
    radius = candidate['edit_radius_mm']
    lower, upper = candidate['edit_axial_range_mm']
    box = trimesh.creation.box(bounds=[[-radius, -radius, lower], [radius, radius, upper]])
    box.vertices = box.vertices @ frame(candidate['opening_axis']).T + candidate['center_mm']
    return solid(box)


def spherical_cutter(radius, center):
    for subdivisions in (4, 5, 6, 7, 8):
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.)
        inradius = np.min(np.einsum('ij,ij->i', mesh.face_normals, mesh.triangles_center))
        outer_radius = (radius + .00015) / inradius
        if outer_radius - radius <= .0008:
            mesh.apply_scale(outer_radius)
            mesh.apply_translation(center)
            return solid(mesh)
    raise ValueError('Required sphere discretization exceeds bounded precision export')


def default_repair(root):
    original, scale = load_A(root)
    mating, feature = load_B(root)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    if not frozen:
        raise ValueError('No frozen target')
    candidate = frozen[0]
    region = edit_region(candidate)
    cutter = spherical_cutter(feature['radius_mm'], candidate['center_mm'])
    envelope = solid(original.convex_hull) ^ region
    result = (solid(original) - region) + (envelope - cutter)
    modified = mesh_from(result)
    output = root / 'outputs/stage_repair'
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'repaired.npz', vertices=modified.vertices / scale, faces=modified.faces)
    save(output / 'operation.json', dict(method='bounded_spherical_cavity_from_frozen_A_and_complete_B',
        candidate_id=candidate['id'], nominal_radius_mm=feature['radius_mm'],
        numerical_radial_allowance_mm=.001, center_or_global_scale_changed=False,
        nominal_clearance_mm=0., B_modified=False, maximum_cutter_discretization_mm=.0008))


def repair_check(root, export_model=True):
    original, scale = load_A(root)
    modified, _ = load_A(root, repaired=True)
    original_solid, modified_solid = solid(original), solid(modified)
    removed = original_solid - modified_solid
    added = modified_solid - original_solid
    changed = removed + added
    frozen = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    if not frozen:
        raise ValueError('A-supported frozen interface candidate required before repair')
    allowed = None
    for candidate in frozen:
        region = edit_region(candidate)
        allowed = region if allowed is None else allowed + region
    outside = changed if allowed is None else changed - allowed
    volume, exterior = abs(float(changed.volume())), abs(float(outside.volume()))
    output = root / 'outputs/stage_repair'
    model = output / 'A_repaired.ply'
    if export_model:
        modified.export(model)
    return dict(**repair_decision(volume, float(original.volume), exterior),
        changed_material_mm3=volume, changed_fraction=float(volume / original.volume),
        removed_material_mm3=abs(float(removed.volume())), added_material_mm3=abs(float(added.volume())),
        outside_frozen_edit_region_mm3=exterior,
        A_global_scale_changed=False, B_modified=False,
        candidates=[dict(id='repair', A_model=str(model))])


def validate_pose(rotation, translation):
    rotation, translation = np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)
    if rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError('Invalid pose')
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-7):
        raise ValueError('Rigid A pose required; no scale or reflection')
    return rotation, translation


def evaluate(housing, mating, candidate, feature, rotation, translation):
    rotation, translation = validate_pose(rotation, translation)
    target = np.asarray(candidate['center_mm']) @ rotation.T + translation
    center_error = float(np.linalg.norm(target - feature['center_mm']))
    material = solid(housing).transform(np.column_stack([rotation, translation]))
    overlap = abs(float((material ^ solid(mating)).volume()))
    radius = feature['radius_mm']
    center_in_A = (np.asarray(feature['center_mm']) - translation) @ rotation
    proof = support(housing, center_in_A, radius, candidate['opening_axis'], tolerance_fraction=.001 / radius)
    distances = np.asarray([np.nan if value is None else value for value in proof['radial_distances_mm']])
    radial_error = float(np.nanmax(np.abs(distances - radius))) if np.isfinite(distances).any() else None
    radial_pass = bool(np.isfinite(distances).all() and np.all(np.abs(distances - radius) <= .001))
    return dict(static_pass=bool(center_error <= .001 and radial_pass and proof['passed'] and overlap <= 1e-6),
        center_error_mm=center_error, radial_error_mm=radial_error, radial_fit_pass=radial_pass,
        support=proof, full_B_overlap_mm3=overlap, full_B_collision_pass=overlap <= 1e-6,
        nominal_clearance_mm=0., radial_numerical_tolerance_mm=.001)


def pose_proposals(candidate, feature):
    source = frame(candidate['opening_axis'])
    target = frame(feature['opening_axis'])
    for tilt in (0., -10., 10., -20., 20.):
        for roll in range(0, 360, 30):
            rotation = target @ Rotation.from_euler('xz', [tilt, roll], degrees=True).as_matrix() @ source.T
            translation = np.asarray(feature['center_mm']) - np.asarray(candidate['center_mm']) @ rotation.T
            yield dict(candidate_id=candidate['id'], A_to_B_R=rotation.tolist(), A_to_B_t_mm=translation.tolist(),
                tilt_deg=tilt, roll_deg=roll)


def assemble(root, proposed_poses=None):
    housing, scale = load_A(root, repaired=True)
    mating, feature = load_B(root)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    records, successes = [], []
    for candidate in frozen:
        proposals = list(pose_proposals(candidate, feature)) if proposed_poses is None else [
            pose for pose in proposed_poses if pose['candidate_id'] == candidate['id']]
        if len(proposals) > 312:
            raise ValueError('Too many poses per frozen candidate')
        for pose in proposals:
            report = evaluate(housing, mating, candidate, feature, pose['A_to_B_R'], pose['A_to_B_t_mm'])
            record = dict(pose, **report)
            records.append(record)
            if report['static_pass']:
                successes.append(record)
        save(output / 'search_progress.json', dict(records=records, successes=len(successes)), replace=True)
    result = dict(passed=False, candidates=[], all_records=records, feasible_poses=successes,
        B_feature_from_complete_B=feature, geometric_symmetry_not_unique_GT_pose=True,
        B_modified=False, GT_used=False, path_checked=False, visible_protection='deferred_not_passed')
    if successes:
        selected = successes[0]
        rotation, translation = validate_pose(selected['A_to_B_R'], selected['A_to_B_t_mm'])
        exported_a, exported_b = housing.copy(), mating.copy()
        exported_a.visual = trimesh.visual.ColorVisuals(exported_a, vertex_colors=[85, 155, 225, 255])
        exported_b.visual = trimesh.visual.ColorVisuals(exported_b, vertex_colors=[245, 155, 45, 255])
        transform = np.eye(4)
        transform[:3, :3] = rotation * .001
        transform[:3, 3] = translation * .001
        scene = trimesh.Scene()
        scene.add_geometry(exported_a, node_name='A', geom_name='A', transform=transform)
        scene.add_geometry(exported_b, node_name='B', geom_name='B', transform=np.diag([.001, .001, .001, 1.]))
        scene.export(output / 'assembly.glb')
        loaded = trimesh.load(output / 'assembly.glb', force='scene', process=False)
        parts = {}
        for node in loaded.graph.nodes_geometry:
            matrix, name = loaded.graph[node]
            mesh = loaded.geometry[name].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            parts[node] = mesh
        local_a = parts['A'].copy()
        local_a.vertices = (local_a.vertices - translation) @ rotation
        candidate = next(item for item in frozen if item['id'] == selected['candidate_id'])
        recheck = evaluate(local_a, parts['B'], candidate, feature, rotation, translation)
        B_error = float(np.max(np.abs(parts['B'].vertices - mating.vertices)))
        B_faces_unchanged = bool(np.array_equal(parts['B'].faces, mating.faces))
        result.update(passed=bool(recheck['static_pass'] and B_error <= .001 and B_faces_unchanged),
            selected=selected, export_validation=dict(recheck, B_vertex_error_mm=B_error,
                B_faces_unchanged=B_faces_unchanged),
            candidates=[dict(id=candidate['id'], assembly=str(output / 'assembly.glb'))])
    save(output / 'results.json', result, replace=True)
    return result
