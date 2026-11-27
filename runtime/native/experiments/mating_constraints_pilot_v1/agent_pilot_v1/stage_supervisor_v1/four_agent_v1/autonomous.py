import copy
import re

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from common import digest, object_hash, read, save
from submission_preflight_v1 import candidate_header
import assembly_objective_v1 as objective


SCHEMA = 'agent_relation_v1'
BUILTIN_TYPES = frozenset(('spherical_socket_ball', 'rectangular_through_channel',
    'rectangular_block_in_fixed_recess', 'orthogonal_corner_frame_plate'))
LENGTH_TOLERANCE_MM = .001
COLLISION_TOLERANCE_MM3 = 1e-6


class SurfaceQuery:
    def __init__(self, mesh):
        self.triangles = mesh.triangles
        self.centers = self.triangles.mean(axis=1)
        self.tree = cKDTree(self.centers)
        self.radius = float(np.linalg.norm(self.triangles - self.centers[:, None, :], axis=2).max())

    def closest(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        _, seeds = self.tree.query(points)
        initial = trimesh.triangles.closest_point(self.triangles[seeds], points)
        upper = np.linalg.norm(initial - points, axis=1)
        closest, distances, faces = [], [], []
        for point, bound in zip(points, upper):
            indices = self.tree.query_ball_point(point, np.nextafter(bound + self.radius, np.inf))
            triangles = self.triangles[indices]
            projected = trimesh.triangles.closest_point(triangles, np.repeat(point[None, :], len(indices), axis=0))
            values = np.linalg.norm(projected - point, axis=1)
            best = int(values.argmin())
            closest.append(projected[best])
            distances.append(values[best])
            faces.append(indices[best])
        return np.asarray(closest), np.asarray(distances), np.asarray(faces, dtype=int)


def capability_contract():
    return dict(workflow='v1', method='agent-written sandbox solver, executor-owned measurements',
        candidates_output='/work/candidates.json', poses_output='/work/poses.json',
        candidate_schema=dict(schema=SCHEMA, reason='current A/B evidence and uncertainty',
            candidates=[dict(id='chosen_by_agent', hypothesis='relation to be checked',
                A_features={'feature_name': ['current original A triangle indices']},
                B_features={'feature_name': ['current B triangle indices']},
                constraints=['surface_contact', 'normal_alignment', 'centroid_distance'])]),
        constraints=dict(surface_contact=dict(kind='surface_contact', a='A feature name', b='B feature name'),
            normal_alignment=dict(kind='normal_alignment', a='A feature name', b='B feature name',
                relation='parallel or opposed', max_degrees='finite 0..10, frozen before editing'),
            centroid_distance=dict(kind='centroid_distance', a='A feature name', b='B feature name',
                min_mm='finite nonnegative', max_mm='finite >= min_mm, frozen before editing')),
        pose_schema=[dict(candidate_id='current candidate id', A_to_B_R='3x3 proper rotation', A_to_B_t_mm='3-vector')],
        limits=dict(candidates=4, features_per_body=12, faces_per_feature=512, constraints_per_candidate=16, poses=128),
        coordinates='A original solid faces, scaled by scale_mm_per_model_unit; B_full.ply already in mm; output repaired.npz stays native',
        success='Numeric static-contact relation only; target identity, structural fidelity and uncertainty remain reviewed',
        immutable_checks=['actual face support', 'full B collision <=1e-6 mm3', 'contact <=0.001 mm',
            'rigid pose', 'source hashes', 'GLB recheck', 'separated negative controls'],
        unsupported='Compose geometric primitives using your own solver. If a necessary relation cannot be represented, report the specific gap; never substitute collision-only success.')


def validate_type(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]{2,79}', value):
        raise ValueError('Use a descriptive attachment label, not a path or executable name')
    return value


def uses_generic(attachment_type, proposal=None, root=None):
    if isinstance(proposal, dict) and proposal.get('schema') == SCHEMA:
        return True
    if root is not None:
        path = root / 'outputs/agent_frozen/candidates.json'
        if path.exists() and read(path).get('relation_schema') == SCHEMA:
            return True
    return attachment_type not in BUILTIN_TYPES


def finite_number(value, label, minimum=0., maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(label + ' must be a finite number')
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(label + ' is outside the allowed range')
    return float(value)


def patch(mesh, indices):
    if (not isinstance(indices, list) or not 1 <= len(indices) <= 512
            or any(type(index) is not int or not 0 <= index < len(mesh.faces) for index in indices)
            or len(indices) != len(set(indices))):
        raise ValueError('A feature needs 1..512 distinct current mesh face indices')
    triangles = mesh.triangles[indices]
    points = np.concatenate((triangles.mean(axis=1), triangles.reshape(-1, 3)))
    points = np.unique(points, axis=0)
    area = float(mesh.area_faces[indices].sum())
    if area <= 1e-12:
        raise ValueError('Feature has no measurable surface area')
    normal = np.sum(mesh.face_normals[indices] * mesh.area_faces[indices, None], axis=0)
    length = float(np.linalg.norm(normal))
    return dict(points_mm=points.tolist(), centroid_mm=points.mean(0).tolist(),
        area_mm2=area, normal=None if length < 1e-10 * area else (normal / length).tolist(),
        normal_anchors_mm=triangles.mean(axis=1).tolist(), normal_weights=mesh.area_faces[indices].tolist())


def features(mesh, values):
    if not isinstance(values, dict) or not 1 <= len(values) <= 12:
        raise ValueError('Provide 1..12 named features anchored to actual faces')
    result = {}
    for name, indices in values.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', name):
            raise ValueError('Invalid feature name')
        result[name] = dict(face_indices=indices, **patch(mesh, indices))
    return result


def validate_constraints(items, moving, fixed):
    if not isinstance(items, list) or not 1 <= len(items) <= 16:
        raise ValueError('Provide 1..16 declarative constraints, not a pass claim')
    contacts = 0
    for item in items:
        if not isinstance(item, dict) or item.get('a') not in moving or item.get('b') not in fixed:
            raise ValueError('Every constraint must refer to measured A and B features')
        kind = item.get('kind')
        if kind == 'surface_contact':
            if set(item) != {'kind', 'a', 'b'}:
                raise ValueError('Contact uses the fixed length tolerance; no adjustable success threshold')
            contacts += 1
        elif kind == 'normal_alignment':
            if set(item) != {'kind', 'a', 'b', 'relation', 'max_degrees'} or item['relation'] not in ('parallel', 'opposed'):
                raise ValueError('Normal relation must be parallel or opposed')
            finite_number(item['max_degrees'], 'max_degrees', maximum=10.)
            if moving[item['a']]['normal'] is None or fixed[item['b']]['normal'] is None:
                raise ValueError('This patch does not define a stable mean normal')
        elif kind == 'centroid_distance':
            if set(item) != {'kind', 'a', 'b', 'min_mm', 'max_mm'}:
                raise ValueError('Distance interval requires explicit frozen bounds')
            minimum = finite_number(item['min_mm'], 'min_mm')
            finite_number(item['max_mm'], 'max_mm', minimum=minimum)
        else:
            raise ValueError('Unmeasurable constraint: compose supported geometric predicates or report a capability gap')
    if not contacts:
        raise ValueError('Collision freedom alone is not assembly; at least one measured contact is required')
    return copy.deepcopy(items)


def candidates(root, proposal):
    from adapters import load_A
    from regions import solid
    candidate_header(proposal)
    if not isinstance(proposal['reason'], str) or len(proposal['reason'].strip()) < 12:
        raise ValueError('Explain the current A/B relation hypothesis')
    entries = proposal['candidates']
    if not isinstance(entries, list) or not 1 <= len(entries) <= 4:
        raise ValueError('Propose 1..4 bounded relation candidates')
    moving, scale = load_A(root)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    solid(moving)
    solid(fixed)
    records, identities = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'id', 'hypothesis', 'A_features', 'B_features', 'constraints'}:
            raise ValueError('Candidate requires id, hypothesis, A_features, B_features and constraints')
        identity = entry['id']
        if not isinstance(identity, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', identity) or identity in identities:
            raise ValueError('Candidate ids must be distinct safe names')
        if not isinstance(entry['hypothesis'], str) or len(entry['hypothesis'].strip()) < 12:
            raise ValueError('Describe what the proposed relation would establish, including ambiguity')
        identities.add(identity)
        moving_features, fixed_features = features(moving, entry['A_features']), features(fixed, entry['B_features'])
        constraints = validate_constraints(entry['constraints'], moving_features, fixed_features)
        records.append(dict(id=identity, hypothesis=entry['hypothesis'], A_features=moving_features,
            B_features=fixed_features, constraints=constraints, local_support_verified=True,
            B_used_for_location=True, GT_used=False, relation_semantics_certified=False))
    return dict(candidates=records, A_sha256=digest(root / 'outputs/solid_repair_final/raw.npz'),
        B_sha256=digest(root / 'inputs/B_full.ply'), scale_mm_per_native_unit=scale,
        relation_schema=SCHEMA, relation_contract_hash=object_hash(proposal),
        selection=proposal, reason=proposal['reason'], independent_measurement=True,
        relation_semantics_certified=False, GT_used=False)


def current_feature(mesh, frozen, query=None):
    anchors = np.asarray(frozen['points_mm'])
    query = query or SurfaceQuery(mesh)
    points, distances, triangles = query.closest(anchors)
    _, _, normal_faces = query.closest(frozen['normal_anchors_mm'])
    normals = mesh.face_normals[normal_faces]
    normal = np.average(normals, axis=0, weights=frozen['normal_weights'])
    length = float(np.linalg.norm(normal))
    return dict(points=points, centroid=points.mean(0),
        normal=None if length < 1e-8 else normal / length,
        maximum_anchor_displacement_mm=float(distances.max()))


class Evaluator:
    def __init__(self, moving, fixed, candidate):
        from regions import solid
        self.moving, self.fixed, self.candidate = moving, fixed, candidate
        self.moving_solid, self.fixed_solid = solid(moving), solid(fixed)
        query = SurfaceQuery(moving)
        self.features = {name: current_feature(moving, value, query) for name, value in candidate['A_features'].items()}
        self.fixed_patches = {name: SurfaceQuery(trimesh.Trimesh(vertices=fixed.vertices,
            faces=fixed.faces[value['face_indices']], process=False)) for name, value in candidate['B_features'].items()}

    def evaluate(self, rotation, translation):
        from adapters import validate_pose
        rotation, translation = validate_pose(rotation, translation)
        transform = np.column_stack((rotation, translation))
        overlap = abs(float((self.moving_solid.transform(transform) ^ self.fixed_solid).volume()))
        moving_volume, fixed_volume = float(self.moving_solid.volume()), float(self.fixed_solid.volume())
        overlap_limit = objective.volume_limit(moving_volume, fixed_volume, COLLISION_TOLERANCE_MM3)
        checks, precision_checks, measurements = [], [], []
        for item in self.candidate['constraints']:
            moving = self.features[item['a']]
            fixed = self.candidate['B_features'][item['b']]
            kind = item['kind']
            if kind == 'surface_contact':
                points = moving['points'] @ rotation.T + translation
                _, distances, _ = self.fixed_patches[item['b']].closest(points)
                value = float(distances.min())
                distance_limit = objective.contact_limit(moving['points'], fixed['points_mm'], LENGTH_TOLERANCE_MM)
                passed = value <= distance_limit
                precision_passed = value <= LENGTH_TOLERANCE_MM
            elif kind == 'centroid_distance':
                value = float(np.linalg.norm(moving['centroid'] @ rotation.T + translation - fixed['centroid_mm']))
                passed = item['min_mm'] <= value <= item['max_mm']
                precision_passed = passed
            else:
                if moving['normal'] is None:
                    value, passed = None, False
                else:
                    cosine = float(np.dot(rotation @ moving['normal'], fixed['normal']))
                    cosine = -cosine if item['relation'] == 'opposed' else abs(cosine)
                    value = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
                    passed = value <= item['max_degrees']
                precision_passed = passed
            checks.append(bool(passed))
            precision_checks.append(bool(precision_passed))
            measurement = dict(constraint=item, value=value, passed=bool(passed))
            if objective.is_demo() and kind == 'surface_contact':
                measurement.update(limit_mm=distance_limit, precision_contact_pass=bool(precision_passed))
            measurements.append(measurement)
        result = dict(static_pass=bool(overlap <= overlap_limit and all(checks)),
            full_B_overlap_mm3=overlap, relation_checks=measurements,
            maximum_anchor_displacement_mm=max(value['maximum_anchor_displacement_mm'] for value in self.features.values()),
            relation_semantics_certified=False, path_checked=False)
        if objective.is_demo():
            warnings = []
            if COLLISION_TOLERANCE_MM3 < overlap <= overlap_limit:
                warnings.append('minor_overlap_allowed_for_relation_demo')
            if all(checks) and not all(precision_checks):
                warnings.append('contact_gap_allowed_for_relation_demo')
            result.update(assembly_objective=objective.DEMO, precise_fit_certified=False,
                precision_static_pass=bool(overlap <= COLLISION_TOLERANCE_MM3 and all(precision_checks)),
                full_B_overlap_fraction=overlap / min(moving_volume, fixed_volume),
                overlap_limit_mm3=overlap_limit, gross_interference_pass=overlap <= overlap_limit,
                warnings=warnings)
        return result


def assemble(root, proposals):
    from adapters import load_A, validate_pose
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    if frozen.get('relation_schema') != SCHEMA:
        raise ValueError('Freeze and review the proposed relation before pose execution')
    measured = candidates(root, frozen['selection'])
    for key in ('A_sha256', 'B_sha256', 'relation_contract_hash', 'candidates', 'scale_mm_per_native_unit'):
        if object_hash(measured[key]) != object_hash(frozen[key]):
            raise ValueError('Frozen relation or its source geometry changed')
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= 128:
        raise ValueError('No type-specific default search: write sandbox poses.json with 1..128 current candidate poses')
    moving, _ = load_A(root, repaired=True)
    baseline, _ = load_A(root)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    lookup = {row['id']: row for row in frozen['candidates']}
    evaluators = {identity: Evaluator(moving, fixed, row) for identity, row in lookup.items()}
    original_evaluators = {identity: Evaluator(baseline, fixed, row) for identity, row in lookup.items()}
    records, baseline_records = [], []
    for pose in proposals:
        if not isinstance(pose, dict) or set(pose) != {'candidate_id', 'A_to_B_R', 'A_to_B_t_mm'} or pose['candidate_id'] not in lookup:
            raise ValueError('Poses must reference a current candidate; no replacement criteria or pass fields')
        rotation, translation = validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
        records.append(dict(pose, **evaluators[pose['candidate_id']].evaluate(rotation, translation)))
        baseline_records.append(dict(pose, **original_evaluators[pose['candidate_id']].evaluate(rotation, translation)))
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    successes = [row for row in records if row['static_pass']]
    result = dict(passed=False, candidates=[], all_records=records, feasible_poses=successes,
        same_poses_original_baseline=baseline_records, B_modified=False, GT_used=False,
        relation_contract_hash=frozen['relation_contract_hash'], relation_semantics_certified=False,
        fit_type=SCHEMA, path_checked=False, acceptance_level='failed')
    chosen = successes[0] if successes else records[0]
    rotation, translation = validate_pose(chosen['A_to_B_R'], chosen['A_to_B_t_mm'])
    evaluator = evaluators[chosen['candidate_id']]
    displacement = 4 * (np.linalg.norm(moving.extents) + np.linalg.norm(fixed.extents) + np.linalg.norm(translation) + 1)
    negatives = [evaluator.evaluate(rotation, translation + np.eye(3)[axis] * displacement)['static_pass'] for axis in range(3)]
    result['negative_controls'] = dict(separated_poses_rejected=not any(negatives), tested=3)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation * .001, translation * .001
    scene = trimesh.Scene()
    moving.visual.face_colors, fixed.visual.face_colors = [85, 155, 225, 255], [245, 155, 45, 255]
    scene.add_geometry(moving, geom_name='A', node_name='A', transform=transform)
    scene.add_geometry(fixed, geom_name='B', node_name='B', transform=np.diag([.001, .001, .001, 1]))
    path = output / ('assembly.glb' if successes else 'failed_candidate.glb')
    scene.export(path)
    reloaded = trimesh.load(path, force='scene', process=False)
    parts = {}
    for node in reloaded.graph.nodes_geometry:
        matrix, name = reloaded.graph[node]
        mesh = reloaded.geometry[name].copy()
        mesh.apply_transform(matrix)
        mesh.apply_scale(1000.)
        parts[node] = mesh
    local = parts['A'].copy()
    local.vertices = (local.vertices - translation) @ rotation
    exported = Evaluator(local, parts['B'], lookup[chosen['candidate_id']]).evaluate(rotation, translation)
    immutable = (parts['B'].vertices.shape == fixed.vertices.shape and np.array_equal(parts['B'].faces, fixed.faces)
        and np.max(abs(parts['B'].vertices - fixed.vertices)) <= LENGTH_TOLERANCE_MM
        and digest(root / 'inputs/B_full.ply') == frozen['B_sha256'])
    passed = bool(successes and exported['static_pass'] and immutable and not any(negatives))
    result.update(passed=passed, selected=chosen, export_validation=dict(exported, B_unchanged=bool(immutable)),
        candidates=[dict(id=chosen['candidate_id'], assembly=str(path))],
        acceptance_level='measured_static_relation_only' if passed else 'failed')
    save(output / 'results.json', result)
    return result
