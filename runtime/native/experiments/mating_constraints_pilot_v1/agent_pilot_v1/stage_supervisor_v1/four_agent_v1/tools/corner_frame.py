from itertools import product

import numpy as np
import trimesh

from common import digest, read, save
from exploration import corner_profile, require_profile
from containment_geometry import air_interval, axis_hits, solid, structural_frame
from tools.rectangular_recess import frame_for


def planar_frame(mesh):
    normals = mesh.face_normals
    weights = mesh.area_faces
    _, eigenvectors = np.linalg.eigh(normals.T @ (normals * weights[:, None]))
    normal = eigenvectors[:, -1]
    first, second = eigenvectors[:, 0], eigenvectors[:, 1]
    projected = np.column_stack([normals @ first, normals @ second])
    strength = np.sum(projected**2, axis=1)
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    phase = np.sum(weights * strength * np.exp(4j * angles))
    angle = float(np.angle(phase) / 4)
    tangent = first * np.cos(angle) + second * np.sin(angle)
    return np.column_stack([tangent, np.cross(normal, tangent), normal])


def wall_samples(mesh, candidate):
    basis = np.asarray(candidate['frame'])
    coordinates = mesh.vertices @ basis
    triangles = coordinates[mesh.faces]
    origin = np.asarray(candidate['corner_mm']) @ basis
    lengths = np.asarray(candidate['arm_lengths_mm'])
    thickness = float(candidate['thickness_mm'])
    records = []
    for axis in (0, 1):
        samples = []
        other = 1 - axis
        for along, height in product((.15, .325, .5, .675, .85), (-.3, 0., .3)):
            query = origin.copy()
            query[axis] += .25 * lengths[axis]
            query[other] += along * lengths[other]
            query[2] += height * thickness
            hits = axis_hits(triangles, query, axis)
            below = hits[hits < query[axis] - 1e-6]
            if len(below) < 2 or len(below) % 2:
                continue
            query[axis] = below[-1]
            if abs(query[axis] - origin[axis]) > .12 * max(lengths):
                continue
            samples.append(query @ basis.T)
        records.append(np.asarray(samples).reshape(-1, 3))
    return records


def detect_corners(mesh, proposals=None):
    solid(mesh)
    frames = [planar_frame(mesh), structural_frame(mesh)]
    accepted = []
    if proposals is not None and (not isinstance(proposals, list) or not 1 <= len(proposals) <= 32):
        raise ValueError('Provide one to 32 A-only seed_mm proposals')
    for basis in frames:
        coordinates = mesh.vertices @ basis
        limits = np.array([coordinates.min(0), coordinates.max(0)])
        extent = np.ptp(limits, axis=0)
        thin = int(np.argmin(extent))
        if extent[thin] > .4 * np.max(extent):
            continue
        triangles = coordinates[mesh.faces]
        seeds = [limits.mean(0)] + [limits.mean(0) + np.asarray(offset) * extent * .15
            for offset in product((-1, 0, 1), repeat=3) if any(offset) and offset[thin] == 0]
        if proposals is not None:
            seeds = [np.asarray(proposal['seed_mm'], dtype=float) @ basis for proposal in proposals]
        for seed in seeds:
            intervals = [air_interval(triangles, seed, axis, limits) for axis in range(3)]
            if any(interval is None for interval in intervals):
                continue
            walls = np.asarray([interval['walls'] for interval in intervals])
            axes = [axis for axis in range(3) if axis != thin]
            if walls[thin].any() or not all(walls[axis].sum() == 1 for axis in axes):
                continue
            local_corner = seed.copy()
            directions, lengths = [], []
            for axis in axes:
                side = int(np.flatnonzero(walls[axis])[0])
                local_corner[axis] = intervals[axis]['interval'][side]
                directions.append(basis[:, axis] * (1 if side == 0 else -1))
                lengths.append(abs(limits[1-side, axis] - local_corner[axis]))
            local_corner[thin] = limits[:, thin].mean()
            frame = np.column_stack([*directions, np.cross(*directions)])
            corner = local_corner @ basis.T
            if min(lengths) < .4 * max(extent):
                continue
            if any(np.linalg.norm(corner - np.asarray(row['corner_mm'])) < .05 * max(extent) for row in accepted):
                continue
            candidate = dict(id='corner_%02d' % len(accepted), frame=frame.tolist(), corner_mm=corner.tolist(),
                arm_lengths_mm=lengths, thickness_mm=float(extent[thin]),
                bounds_mm=mesh.bounds.tolist(), local_support_verified=True,
                B_used_for_location=False, GT_used=False,
                evidence='A-only two one-sided air intervals, two perpendicular material walls and 15 finite surface probes per wall')
            samples = wall_samples(mesh, candidate)
            if min(map(len, samples)) < 12:
                continue
            candidate['wall_probe_counts'] = list(map(len, samples))
            candidate['wall_samples_mm'] = [points.tolist() for points in samples]
            accepted.append(candidate)
            if len(accepted) == 4:
                return accepted
    return accepted


def candidates(root, proposals=None):
    from adapters import load_A
    mesh, scale = load_A(root)
    result = dict(candidates=detect_corners(mesh, proposals),
        A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
        scale_mm_per_native_unit=scale, B_used=False, GT_used=False)
    save(root / 'outputs/agent_frozen/candidates.json', result)
    return result


class Evaluator:
    def __init__(self, moving, fixed, candidate, acceptance_profile):
        self.policy = require_profile(acceptance_profile)
        if self.policy != corner_profile():
            raise ValueError('Wrong geometry acceptance profile')
        self.moving, self.fixed, self.candidate = moving, fixed, candidate
        self.material, self.fixed_material = solid(moving), solid(fixed)
        self.samples = wall_samples(moving, candidate)
        self.basis = frame_for(fixed)
        local = fixed.vertices @ self.basis
        self.bounds = np.array([local.min(0), local.max(0)])
        self.extent = np.ptp(self.bounds, axis=0)
        if abs(fixed.volume) / np.prod(self.extent) < .995:
            raise ValueError('Fixed mate must be a complete supported rectangular plate')
        self.thin = int(np.argmin(self.extent))
        self.gap_limit = self.policy['maximum_contact_gap_thickness_fraction'] * self.extent[self.thin]
        self.penetration_limit = self.policy['maximum_contact_penetration_thickness_fraction'] * self.extent[self.thin]

    def evaluate(self, rotation, translation):
        from adapters import validate_pose
        rotation, translation = validate_pose(rotation, translation)
        transformed_basis = rotation @ np.asarray(self.candidate['frame'])
        align = transformed_basis.T @ self.basis
        correspondence = np.argmax(abs(align), axis=1)
        axis_error = float(np.degrees(np.arccos(np.clip(np.min(abs(align[np.arange(3), correspondence])), 0, 1))))
        orientations = len(set(correspondence)) == 3 and correspondence[2] == self.thin
        pose = np.column_stack([rotation, translation])
        overlap = abs(float((self.material.transform(pose) ^ self.fixed_material).volume()))
        fraction = overlap / min(abs(self.moving.volume), abs(self.fixed.volume))
        surface_records = []
        near_fraction, strict_fraction = [], []
        thickness_ratio = 0.
        for axis, points in enumerate(self.samples):
            if not len(points):
                surface_records.append(dict(probe_count=0, near_fraction=0., contact_length_mm=0.))
                near_fraction.append(0.)
                strict_fraction.append(0.)
                continue
            world = points @ rotation.T + translation
            local = world @ self.basis
            corresponding = int(correspondence[axis])
            other = int(correspondence[1-axis])
            sign = 1 if align[axis, corresponding] >= 0 else -1
            plane = self.bounds[0, corresponding] if sign > 0 else -self.bounds[1, corresponding]
            gaps = plane - sign * local[:, corresponding]
            inside = np.ones(len(points), dtype=bool)
            for coordinate in (other, self.thin):
                inside &= (local[:, coordinate] >= self.bounds[0, coordinate] - .001) & (local[:, coordinate] <= self.bounds[1, coordinate] + .001)
            near = inside & (gaps >= -self.penetration_limit) & (gaps <= self.gap_limit)
            strict = inside & (abs(gaps) <= self.policy['strict_length_mm'])
            length = float(np.ptp(local[near, other])) if near.sum() > 1 else 0.
            needed_length = self.policy['minimum_contact_length_plate_fraction'] * self.extent[other]
            surface_records.append(dict(probe_count=len(points), near_fraction=float(near.mean()),
                minimum_gap_mm=float(gaps.min()), maximum_gap_mm=float(gaps.max()),
                median_gap_mm=float(np.median(gaps)), contact_length_mm=length, required_contact_length_mm=float(needed_length),
                length_pass=bool(length >= needed_length)))
            near_fraction.append(float(near.mean()) if length >= needed_length else 0.)
            strict_fraction.append(float(strict.mean()) if length >= needed_length else 0.)
        placed_vertices = (self.moving.vertices @ rotation.T + translation) @ self.basis
        height_bounds = [placed_vertices[:, self.thin].min(), placed_vertices[:, self.thin].max()]
        height_overlap = max(0., min(height_bounds[1], self.bounds[1, self.thin]) - max(height_bounds[0], self.bounds[0, self.thin]))
        thickness_ratio = height_overlap / min(height_bounds[1]-height_bounds[0], self.extent[self.thin])
        fit = bool(orientations and axis_error <= self.policy['maximum_axis_error_degrees']
            and min(near_fraction) >= self.policy['minimum_supported_probe_fraction']
            and thickness_ratio >= self.policy['minimum_thickness_overlap_fraction'])
        approximate = bool(fit and fraction <= self.policy['maximum_overlap_fraction_smaller_part'])
        strict = bool(fit and min(strict_fraction) >= self.policy['minimum_supported_probe_fraction']
            and overlap <= self.policy['strict_collision_mm3'] and axis_error <= .1)
        return dict(static_pass=approximate or strict, approximate_pass=approximate, strict_pass=strict,
            two_surface_fit_pass=fit, surfaces=surface_records, axis_error_degrees=axis_error,
            full_B_overlap_mm3=overlap, overlap_fraction_smaller_part=float(fraction),
            thickness_overlap_mm=float(height_overlap), thickness_overlap_fraction=float(thickness_ratio),
            contact_gap_limit_mm=float(self.gap_limit), penetration_limit_mm=float(self.penetration_limit),
            contact_probe_method='15 actual A surface samples per wall; exact complete-B volume intersection separately')

    def poses(self):
        axes = [axis for axis in range(3) if axis != self.thin]
        origin = np.asarray(self.candidate['corner_mm'])
        for swap, first_sign, second_sign in product((False, True), (-1, 1), (-1, 1)):
            ordered = axes[::-1] if swap else axes
            first = self.basis[:, ordered[0]] * first_sign
            second = self.basis[:, ordered[1]] * second_sign
            target = np.column_stack([first, second, np.cross(first, second)])
            rotation = target @ np.asarray(self.candidate['frame']).T
            reference = self.bounds.mean(0)
            reference[ordered[0]] = self.bounds[0 if first_sign > 0 else 1, ordered[0]]
            reference[ordered[1]] = self.bounds[0 if second_sign > 0 else 1, ordered[1]]
            corner = reference @ self.basis.T
            for first_gap, second_gap, offset in product((0., .05, .1), (0., .05, .1), (-.1, 0., .1)):
                delta = np.array([-first_gap, -second_gap, offset]) * self.extent[self.thin]
                translation = corner + target @ delta - rotation @ origin
                yield dict(candidate_id=self.candidate['id'], A_to_B_R=rotation.tolist(), A_to_B_t_mm=translation.tolist())


def rank(row):
    return (not row['static_pass'], not row['two_surface_fit_pass'], row['overlap_fraction_smaller_part'],
        sum(abs(surface.get('median_gap_mm', 1e6)) for surface in row['surfaces']))


def assemble(root, acceptance_profile, proposals=None):
    from adapters import load_A, validate_pose
    moving, _ = load_A(root, repaired=True)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    original_b_hash = digest(root / 'inputs/B_full.ply')
    frozen = read(root / 'outputs/agent_frozen/candidates.json')['candidates']
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    if proposals is not None and (not isinstance(proposals, list) or len(proposals) > 1248 or any(pose.get('candidate_id') not in {item['id'] for item in frozen} for pose in proposals)):
        raise ValueError('Supply bounded poses referencing current A candidates')
    records = []
    for candidate in frozen:
        evaluator = Evaluator(moving, fixed, candidate, acceptance_profile)
        trials = list(evaluator.poses()) if proposals is None else [pose for pose in proposals if pose['candidate_id'] == candidate['id']]
        if len(trials) > 312:
            raise ValueError('At most 312 poses per candidate')
        cache = {}
        for pose in trials:
            rotation, translation = validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
            key = tuple(np.round(np.r_[rotation.ravel(), translation], 10))
            if key in cache:
                continue
            record = dict(pose, **evaluator.evaluate(rotation, translation))
            cache[key] = record
            records.append(record)
        save(output / 'search_progress.json', dict(tested=len(records), feasible=sum(row['static_pass'] for row in records)))
    successes = sorted([row for row in records if row['static_pass']], key=rank)
    result = dict(passed=False, strict_passed=False, acceptance_level='failed', acceptance_profile=acceptance_profile['id'],
        all_records=records, feasible_poses=successes, candidates=[], B_modified=False, GT_used=False, path_checked=False,
        fit_type='two_orthogonal_inner_planes_with_finite_contact_and_thickness_overlap')
    if records:
        chosen = successes[0] if successes else min(records, key=rank)
        rotation, translation = validate_pose(chosen['A_to_B_R'], chosen['A_to_B_t_mm'])
        candidate = next(row for row in frozen if row['id'] == chosen['candidate_id'])
        transform = np.eye(4)
        transform[:3, :3] = rotation * .001
        transform[:3, 3] = translation * .001
        scene = trimesh.Scene()
        moving.visual.face_colors = [236, 142, 42, 255]
        fixed.visual.face_colors = [43, 133, 213, 255]
        scene.add_geometry(moving, node_name='A', geom_name='A', transform=transform)
        scene.add_geometry(fixed, node_name='B', geom_name='B', transform=np.diag([.001, .001, .001, 1.]))
        filename = 'assembly.glb' if successes else 'failed_candidate.glb'
        scene.export(output / filename)
        reloaded = trimesh.load(output / filename, force='scene', process=False)
        parts = {}
        for node in reloaded.graph.nodes_geometry:
            matrix, name = reloaded.graph[node]
            mesh = reloaded.geometry[name].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            parts[node] = mesh
        local = parts['A'].copy()
        local.vertices = (local.vertices - translation) @ rotation
        check = Evaluator(local, parts['B'], candidate, acceptance_profile).evaluate(rotation, translation)
        check.update(B_vertex_error_mm=float(np.max(abs(parts['B'].vertices-fixed.vertices))),
            B_faces_unchanged=bool(np.array_equal(parts['B'].faces, fixed.faces)),
            B_source_hash_unchanged=original_b_hash == digest(root / 'inputs/B_full.ply'))
        immutable = check['B_vertex_error_mm'] <= .001 and check['B_faces_unchanged'] and check['B_source_hash_unchanged']
        result.update(passed=bool(check['static_pass'] and immutable), strict_passed=bool(check['strict_pass'] and immutable),
            acceptance_level='strict' if check['strict_pass'] and immutable else ('approximate' if check['static_pass'] and immutable else 'failed'),
            selected=chosen, export_validation=check, candidates=[dict(id=candidate['id'], assembly=str(output / filename))])
    save(output / 'results.json', result)
    return result
