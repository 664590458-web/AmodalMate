from itertools import permutations, product

import numpy as np
import trimesh

from common import digest, read, save
from exploration import require_profile
from containment_geometry import air_interval, proper_axis_rotations, solid, structural_frame


def frame_for(mesh):
    normals = mesh.face_normals
    order = np.argsort(-mesh.area_faces)
    first = normals[order[0]]
    second = next((normals[index] for index in order if abs(first @ normals[index]) < .05), None)
    if second is None:
        return structural_frame(mesh)
    second = second - first * (first @ second)
    second /= np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


def block_candidates(mesh):
    solid(mesh)
    frames = [structural_frame(mesh)]
    box_frame = mesh.bounding_box_oriented.primitive.transform[:3, :3]
    frames.append(box_frame)
    records = []
    for frame in frames:
        coordinates = mesh.vertices @ frame
        bounds = np.array([coordinates.min(0), coordinates.max(0)])
        extent = np.ptp(bounds, axis=0)
        fill = float(mesh.volume / np.prod(extent))
        if extent.min() <= 0 or fill < .60:
            continue
        if any(np.allclose(np.sort(extent), np.sort(np.ptp(np.asarray(row['bounds_mm']), axis=0)), rtol=.01) for row in records):
            continue
        records.append(dict(id='block_%02d' % len(records), frame=frame.tolist(), bounds_mm=bounds.tolist(),
            local_support_verified=True, B_used_for_location=False, GT_used=False,
            box_fill_fraction=fill, geometry='solid_rectangular_block',
            evidence='A-only closed solid, orthogonal body frame and bounding-box material occupancy; no B dimensions or GT'))
    return records


def locate_recesses(mesh):
    material = solid(mesh)
    frame = frame_for(mesh)
    coordinates = mesh.vertices @ frame
    bounds = np.array([coordinates.min(0), coordinates.max(0)])
    extent = np.ptp(bounds, axis=0)
    triangles = coordinates[mesh.faces]
    centers = mesh.triangles_center @ frame
    normals = mesh.face_normals @ frame
    seeds = [bounds.mean(0)]
    for index in np.argsort(-mesh.area_faces)[:256]:
        seeds.append(centers[index] + normals[index] * max(.01, float(extent.min()) * .02))
    records = []
    for seed in seeds:
        intervals = [air_interval(triangles, seed, axis, bounds) for axis in range(3)]
        if any(interval is None for interval in intervals):
            continue
        walls = np.array([interval['walls'] for interval in intervals])
        if walls.sum() != 5:
            continue
        limits = np.array([interval['interval'] for interval in intervals]).T
        if np.any(np.ptp(limits, axis=0) < .02 * extent):
            continue
        center = limits.mean(0)
        if any(np.linalg.norm(center - np.asarray(row['bounds_mm']).mean(0)) < .01 * extent.min() for row in records):
            continue
        probes = []
        for axis in range(3):
            other = [index for index in range(3) if index != axis]
            for horizontal, vertical in product((-.2, 0, .2), repeat=2):
                query = center.copy()
                query[other] += np.array([horizontal, vertical]) * np.ptp(limits, axis=0)[other]
                interval = air_interval(triangles, query, axis, bounds)
                probes.append(interval is not None and interval['walls'] == intervals[axis]['walls'] and
                    np.max(np.abs(np.asarray(interval['interval']) - limits[:, axis])) <= .001)
        if not all(probes):
            continue
        cavity = trimesh.creation.box(bounds=limits)
        cavity.vertices = cavity.vertices @ frame.T
        overlap = abs(float((material ^ solid(cavity)).volume()))
        if overlap > 1e-6:
            continue
        axis, side = np.argwhere(~walls)[0]
        records.append(dict(id='recess_%02d' % len(records), frame=frame.tolist(), bounds_mm=limits.tolist(),
            opening_axis=int(axis), opening_side=int(side), wall_support_fraction=float(np.mean(probes)),
            complete_B_inside_recess_mm3=overlap, GT_used=False,
            evidence='Complete B geometry only: five-wall free-space parity, neighboring probes and exact empty-box intersection'))
        if len(records) == 4:
            break
    return records


def slab_bounds(coordinates, faces, axis, lower, upper):
    values = coordinates[:, axis]
    inside = (values >= lower) & (values <= upper)
    points = coordinates[inside]
    bounds = np.array([points.min(0), points.max(0)]) if len(points) else None
    face_values = values[faces]
    minimum, maximum = face_values.min(1), face_values.max(1)
    for plane in (lower, upper):
        selected = faces[(minimum < plane) & (maximum > plane)]
        for first, second in ((0, 1), (1, 2), (2, 0)):
            start, end = coordinates[selected[:, first]], coordinates[selected[:, second]]
            crossing = ((start[:, axis] < plane) & (end[:, axis] > plane)) | ((end[:, axis] < plane) & (start[:, axis] > plane))
            if not crossing.any():
                continue
            start, end = start[crossing], end[crossing]
            fraction = (plane - start[:, axis]) / (end[:, axis] - start[:, axis])
            hits = start + fraction[:, None] * (end - start)
            current = np.array([hits.min(0), hits.max(0)])
            bounds = current if bounds is None else np.array([np.minimum(bounds[0], current[0]), np.maximum(bounds[1], current[1])])
    return bounds


class Evaluator:
    def __init__(self, block, fixed, block_candidate, recess, acceptance_profile):
        self.profile = require_profile(acceptance_profile)
        self.block, self.fixed = block, fixed
        self.block_solid, self.fixed_solid = solid(block), solid(fixed)
        self.block_frame = np.asarray(block_candidate['frame'])
        self.recess = recess
        self.frame = np.asarray(recess['frame'])
        self.limits = np.asarray(recess['bounds_mm'])
        cavity = trimesh.creation.box(bounds=self.limits)
        cavity.vertices = cavity.vertices @ self.frame.T
        self.cavity = solid(cavity)

    def evaluate(self, rotation, translation, exact=True):
        from mating import validate_pose

        rotation, translation = validate_pose(rotation, translation)
        coordinates = (self.block.vertices @ rotation.T + translation) @ self.frame
        bounds = np.array([coordinates.min(0), coordinates.max(0)])
        axis = self.recess['opening_axis']
        other = [index for index in range(3) if index != axis]
        extent, cavity_extent = np.ptp(bounds, axis=0), np.ptp(self.limits, axis=0)
        engagement = max(0., min(bounds[1, axis], self.limits[1, axis]) - max(bounds[0, axis], self.limits[0, axis]))
        required = max(self.profile['minimum_engagement_shorter_fraction'] * min(extent[axis], cavity_extent[axis]),
            self.profile['minimum_engagement_A_length_fraction'] * extent[axis])
        engaged_bounds = slab_bounds(coordinates, self.block.faces, axis, self.limits[0, axis], self.limits[1, axis])
        fit_bounds = bounds if engaged_bounds is None else engaged_bounds
        clearances = np.r_[fit_bounds[0, other] - self.limits[0, other], self.limits[1, other] - fit_bounds[1, other]]
        side = self.recess['opening_side']
        back_penetration = bounds[1, axis] - self.limits[1, axis] if side == 0 else self.limits[0, axis] - bounds[0, axis]
        penetration = float(max(0., -clearances.min(), back_penetration))
        penetration_limit = min(self.profile['maximum_penetration_cap_mm'],
            self.profile['maximum_penetration_cross_section_fraction'] * float(cavity_extent[other].min()))
        alignment = np.abs(self.frame.T @ rotation @ self.block_frame)
        cosine = max(min(alignment[index, mapping[index]] for index in range(3)) for mapping in permutations(range(3)))
        angle = float(np.degrees(np.arccos(np.clip(cosine, 0, 1))))
        clearance_limit = np.tile(cavity_extent[other] * self.profile['maximum_clearance_cross_section_fraction'], 2)
        meaningful = bool(engaged_bounds is not None and engagement >= required - .001 and engagement > 0 and angle <= self.profile['maximum_axis_error_degrees'])
        bounded = bool(penetration <= penetration_limit and np.all(clearances <= clearance_limit))
        result = dict(engagement_mm=float(engagement), required_engagement_mm=float(required), engagement_pass=meaningful,
            transverse_clearances_mm=clearances.tolist(), maximum_envelope_penetration_mm=penetration,
            allowed_penetration_mm=penetration_limit, axis_error_degrees=angle, bounded_fit_pass=bounded,
            full_B_overlap_mm3=None, overlap_fraction_smaller_part=None, A_material_in_recess_mm3=None,
            strict_pass=False, approximate_pass=False, static_pass=False,
            collision_evaluated=False, bounds_in_B_recess_frame_mm=bounds.tolist(),
            engaged_bounds_in_B_recess_frame_mm=None if engaged_bounds is None else engaged_bounds.tolist(),
            envelope_scope='Only engaged axial slab; complete A versus complete B collision remains required')
        if not exact:
            return result
        moved = self.block_solid.transform(np.column_stack([rotation, translation]))
        overlap = abs(float((moved ^ self.fixed_solid).volume()))
        inside = abs(float((moved ^ self.cavity).volume()))
        fraction = overlap / min(abs(float(self.block.volume)), abs(float(self.fixed.volume)))
        material_pass = inside / abs(float(self.block.volume)) >= self.profile['minimum_A_material_in_recess_fraction']
        approximate = bool(meaningful and bounded and material_pass and fraction <= self.profile['maximum_overlap_fraction_smaller_part'])
        strict = bool(meaningful and material_pass and angle <= .1 and penetration <= self.profile['strict_length_mm'] and
            np.max(np.abs(clearances)) <= self.profile['strict_length_mm'] and overlap <= self.profile['strict_collision_mm3'])
        result.update(full_B_overlap_mm3=overlap, overlap_fraction_smaller_part=fraction,
            A_material_in_recess_mm3=inside, material_engagement_pass=bool(material_pass),
            strict_pass=strict, approximate_pass=approximate, static_pass=strict or approximate, collision_evaluated=True)
        return result


def poses(block, candidate, recess):
    body_frame, fixed_frame = np.asarray(candidate['frame']), np.asarray(recess['frame'])
    limits = np.asarray(recess['bounds_mm'])
    axis, side = recess['opening_axis'], recess['opening_side']
    for orientation in proper_axis_rotations():
        rotation = fixed_frame @ orientation @ body_frame.T
        local = block.vertices @ rotation.T @ fixed_frame
        bounds = np.array([local.min(0), local.max(0)])
        for fraction in (1., .75, .5):
            engagement = fraction * min(np.ptp(bounds, axis=0)[axis], np.ptp(limits, axis=0)[axis])
            shift = limits.mean(0) - bounds.mean(0)
            shift[axis] = limits[0, axis] + engagement - bounds[1, axis] if side == 0 else limits[1, axis] - engagement - bounds[0, axis]
            yield dict(candidate_id=candidate['id'], recess_id=recess['id'], A_to_B_R=rotation.tolist(), A_to_B_t_mm=(shift @ fixed_frame.T).tolist())


def assemble(root, acceptance_profile, proposals=None):
    from adapters import load_A

    require_profile(acceptance_profile)
    block, scale = load_A(root, repaired=True)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    before_b = digest(root / 'inputs/B_full.ply')
    candidates = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    recesses = locate_recesses(fixed)
    if proposals is not None and (not isinstance(proposals, list) or len(proposals) > 312):
        raise ValueError('At most 312 agent-proposed rigid poses')
    records = []
    for candidate in candidates:
        for recess in recesses:
            evaluator = Evaluator(block, fixed, candidate, recess, acceptance_profile)
            selected = poses(block, candidate, recess) if proposals is None else [row for row in proposals
                if row['candidate_id'] == candidate['id'] and row.get('recess_id') == recess['id']]
            for pose in selected:
                quick = evaluator.evaluate(pose['A_to_B_R'], pose['A_to_B_t_mm'], exact=False)
                record = dict(pose, **quick)
                if quick['engagement_pass'] and quick['bounded_fit_pass']:
                    record.update(evaluator.evaluate(pose['A_to_B_R'], pose['A_to_B_t_mm']))
                records.append(record)
    accepted = [row for row in records if row['static_pass']]
    result = dict(passed=False, strict_passed=False, acceptance_profile=acceptance_profile['id'],
        acceptance_level='failed', all_records=records, feasible_poses=accepted, candidates=[], recesses=recesses,
        B_modified=False, GT_used=False, path_checked=False,
        fit_type='rectangular_block_in_fixed_recess', workflow_completion_is_not_strict_success=True)
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    pool = accepted or [row for row in records if row['engagement_pass']]
    if pool:
        pool.sort(key=lambda row: (not row['strict_pass'], not row['static_pass'],
            row['maximum_envelope_penetration_mm'], max(0., max(row['transverse_clearances_mm'])), -row['engagement_mm']))
        chosen = pool[0]
        candidate = next(row for row in candidates if row['id'] == chosen['candidate_id'])
        recess = next(row for row in recesses if row['id'] == chosen['recess_id'])
        if not chosen['collision_evaluated']:
            chosen.update(Evaluator(block, fixed, candidate, recess, acceptance_profile).evaluate(chosen['A_to_B_R'], chosen['A_to_B_t_mm']))
        transform = np.eye(4)
        transform[:3, :3] = np.asarray(chosen['A_to_B_R']) * .001
        transform[:3, 3] = np.asarray(chosen['A_to_B_t_mm']) * .001
        filename = 'assembly.glb' if chosen['static_pass'] else 'failed_candidate.glb'
        scene = trimesh.Scene()
        scene.add_geometry(block, geom_name='A', node_name='A', transform=transform)
        scene.add_geometry(fixed, geom_name='B', node_name='B', transform=np.diag([.001, .001, .001, 1]))
        scene.export(output / filename)
        reloaded = trimesh.load(output / filename, force='scene', process=False)
        parts = {}
        for node in reloaded.graph.nodes_geometry:
            matrix, name = reloaded.graph[node]
            mesh = reloaded.geometry[name].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            parts[node] = mesh
        restored = parts['A'].copy()
        rotation, translation = np.asarray(chosen['A_to_B_R']), np.asarray(chosen['A_to_B_t_mm'])
        restored.vertices = (restored.vertices - translation) @ rotation
        check = Evaluator(restored, parts['B'], candidate, recess, acceptance_profile).evaluate(rotation, translation)
        check.update(B_vertex_error_mm=float(np.max(np.abs(parts['B'].vertices - fixed.vertices))),
            B_faces_unchanged=bool(np.array_equal(parts['B'].faces, fixed.faces)), B_source_hash_unchanged=digest(root / 'inputs/B_full.ply') == before_b)
        immutable = check['B_vertex_error_mm'] <= .001 and check['B_faces_unchanged'] and check['B_source_hash_unchanged']
        result.update(passed=bool(check['static_pass'] and immutable), strict_passed=bool(check['strict_pass'] and immutable),
            acceptance_level='strict' if check['strict_pass'] and immutable else ('approximate' if check['approximate_pass'] and immutable else 'failed'),
            selected=chosen, export_validation=check, candidates=[dict(id=candidate['id'], assembly=str(output / filename))])
    save(output / 'results.json', result)
    return result
