from contextlib import contextmanager
import gc
import threading

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from common import HERE, SUP, digest, object_hash, read, save
from geometry_preparation_v1 import Preparation
import autonomous
import assembly_objective_v1 as objective


POLICY = 'assembly_compute_v1'
_LOCK = threading.RLock()
_ACTIVE = False
OriginalQuery = autonomous.SurfaceQuery
OriginalAssemble = autonomous.assemble
MAX_PAIRS = 131072
_PREPARATION = None


def policy_binding():
    paths = [HERE / name for name in ('autonomous.py', 'adapters.py', 'regions.py',
        'stage_worker.py', 'original_assembly_v1.py', 'assembly_compute_v1.py',
        'assembly_compute_worker_v1.py', 'assembly_diagnostics_v1.py', 'assembly_objective_v1.py')]
    paths.append(SUP / 'checks.py')
    return dict(version=POLICY, validators=object_hash({str(path): digest(path) for path in paths}),
        exact_queries=True, max_pairs=MAX_PAIRS, preparation_scope='one_worker_process',
        final_checks_reused=False, workflow_version='v1')


class BatchedQuery(OriginalQuery):
    def __init__(self, mesh, counters=None):
        self.counters = counters if counters is not None else dict(query_points=0, broadphase_pairs=0, exact_triangle_pairs=0)
        self.triangles = mesh.triangles
        self.centers = np.empty((len(self.triangles), 3), dtype=float)
        self.radius, self.coordinate_size = 0., 0.
        for start in range(0, len(self.triangles), MAX_PAIRS):
            triangles = self.triangles[start:start + MAX_PAIRS]
            centers = triangles.mean(axis=1)
            self.centers[start:start + len(triangles)] = centers
            self.radius = max(self.radius, float(np.linalg.norm(triangles - centers[:, None, :], axis=2).max()))
            self.coordinate_size = max(self.coordinate_size, float(np.abs(triangles).max()))
        self.tree = cKDTree(self.centers)

    def closest(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.counters['query_points'] += len(points)
        if not len(points):
            return super().closest(points)
        _, seeds = self.tree.query(points)
        initial = trimesh.triangles.closest_point(self.triangles[seeds], points)
        upper = np.linalg.norm(initial - points, axis=1)
        if not np.isfinite(upper).all():
            return super().closest(points)
        closest, distances, faces = [], [], []
        for point, bound in zip(points, upper):
            neighborhood = self.tree.query_ball_point(point, np.nextafter(bound + self.radius, np.inf), return_sorted=False)
            self.counters['broadphase_pairs'] += len(neighborhood)
            best_value, best_point, best_face = None, None, None
            for offset in range(0, len(neighborhood), MAX_PAIRS):
                indices = np.asarray(neighborhood[offset:offset + MAX_PAIRS], dtype=int)
                triangles = self.triangles[indices]
                separation = np.maximum(np.maximum(triangles.min(axis=1) - point, point - triangles.max(axis=1)), 0.)
                slack = 64 * np.finfo(float).eps * (1 + self.coordinate_size + np.abs(point).max() + bound)
                permitted = np.nextafter(bound + slack, np.inf)
                first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                product = np.einsum('ij,ij->i', first, first) * np.einsum('ij,ij->i', second, second)
                determinant = product - np.einsum('ij,ij->i', first, second) ** 2
                unstable = determinant <= 64 * np.finfo(float).eps * product
                keep = (np.einsum('ij,ij->i', separation, separation) <= permitted ** 2) | unstable
                indices, triangles = indices[keep], triangles[keep]
                if not len(indices):
                    continue
                self.counters['exact_triangle_pairs'] += len(indices)
                projected = trimesh.triangles.closest_point(triangles, np.repeat(point[None, :], len(indices), axis=0))
                values = np.linalg.norm(projected - point, axis=1)
                best = int(values.argmin())
                if (best_value is None or (np.isnan(values[best]) and not np.isnan(best_value)) or values[best] < best_value):
                    best_value, best_point, best_face = values[best], projected[best], indices[best]
            if best_value is None:
                result = super().closest(point[None, :])
                best_point, best_value, best_face = result[0][0], result[1][0], result[2][0]
            closest.append(best_point)
            distances.append(best_value)
            faces.append(best_face)
        return np.asarray(closest), np.asarray(distances), np.asarray(faces, dtype=int)


def release_preparation(*meshes):
    if _PREPARATION is not None:
        _PREPARATION.clear()
    for mesh in meshes:
        mesh._cache.clear()
    gc.collect()


def input_basis(root, objective_record=None):
    paths = ('outputs/solid_repair_final/raw.npz', 'outputs/stage_repair/repaired.npz',
        'outputs/scale_then_axis_v1/observation/scale_only.json',
        'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply')
    return dict(files={name: digest(root / name) for name in paths}, policy=policy_binding(),
        assembly_objective=objective.validate(objective_record) if objective_record is not None else objective.ACTIVE.get())


def finish_export(root, checkpoint, moving, fixed, lookup, evaluator=None):
    from adapters import validate_pose
    records = checkpoint['records']
    successes = [row for row in records if row['static_pass']]
    chosen = successes[0] if successes else records[0]
    rotation, translation = validate_pose(chosen['A_to_B_R'], chosen['A_to_B_t_mm'])
    evaluator = evaluator or autonomous.Evaluator(moving, fixed, lookup[chosen['candidate_id']])
    displacement = 4 * (np.linalg.norm(moving.extents) + np.linalg.norm(fixed.extents) + np.linalg.norm(translation) + 1)
    negatives = [evaluator.evaluate(rotation, translation + np.eye(3)[axis] * displacement)['static_pass'] for axis in range(3)]
    del evaluator
    release_preparation(moving, fixed)
    result = dict(passed=False, candidates=[], all_records=records, feasible_poses=successes,
        same_poses_original_baseline=checkpoint['baseline_records'], B_modified=False, GT_used=False,
        relation_contract_hash=checkpoint['relation_contract_hash'], relation_semantics_certified=False,
        fit_type=autonomous.SCHEMA, path_checked=False, acceptance_level='failed',
        negative_controls=dict(separated_poses_rejected=not any(negatives), tested=3))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation * .001, translation * .001
    scene = trimesh.Scene()
    moving.visual.face_colors, fixed.visual.face_colors = [85, 155, 225, 255], [245, 155, 45, 255]
    scene.add_geometry(moving, geom_name='A', node_name='A', transform=transform)
    scene.add_geometry(fixed, geom_name='B', node_name='B', transform=np.diag([.001, .001, .001, 1]))
    output = root / 'outputs/stage_assembly'
    path = output / ('assembly.glb' if successes else 'failed_candidate.glb')
    scene.export(path)
    del scene
    release_preparation(moving, fixed)
    reloaded = trimesh.load(path, force='scene', process=False)
    parts = {}
    for node in reloaded.graph.nodes_geometry:
        matrix, name = reloaded.graph[node]
        mesh = reloaded.geometry[name]
        mesh.apply_transform(matrix)
        mesh.apply_scale(1000.)
        parts[node] = mesh
    local = parts.pop('A')
    local.vertices = (local.vertices - translation) @ rotation
    exported = autonomous.Evaluator(local, parts['B'], lookup[chosen['candidate_id']]).evaluate(rotation, translation)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    immutable = (parts['B'].vertices.shape == fixed.vertices.shape and np.array_equal(parts['B'].faces, fixed.faces)
        and np.max(abs(parts['B'].vertices - fixed.vertices)) <= autonomous.LENGTH_TOLERANCE_MM
        and digest(root / 'inputs/B_full.ply') == frozen['B_sha256'])
    passed = bool(successes and exported['static_pass'] and immutable and not any(negatives))
    result.update(passed=passed, selected=chosen, export_validation=dict(exported, B_unchanged=bool(immutable)),
        candidates=[dict(id=chosen['candidate_id'], assembly=str(path))],
        acceptance_level='measured_static_relation_only' if passed else 'failed')
    objective.annotate(result, objective.ACTIVE.get())
    save(output / 'results.json', result)
    return result


def assemble(root, proposals, resume=False):
    from adapters import load_A, validate_pose
    output = root / 'outputs/stage_assembly'
    output.mkdir(parents=True, exist_ok=True)
    if not resume:
        for name in ('search_checkpoint.json', 'export_failure.json', 'results.json'):
            (output / name).unlink(missing_ok=True)
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    if frozen.get('relation_schema') != autonomous.SCHEMA:
        raise ValueError('Freeze and review the proposed relation before pose execution')
    measured = autonomous.candidates(root, frozen['selection'])
    for key in ('A_sha256', 'B_sha256', 'relation_contract_hash', 'candidates', 'scale_mm_per_native_unit'):
        if object_hash(measured[key]) != object_hash(frozen[key]):
            raise ValueError('Frozen relation or its source geometry changed')
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= 128:
        raise ValueError('Expected 1..128 current candidate poses')
    moving, _ = load_A(root, repaired=True)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    lookup = {row['id']: row for row in frozen['candidates']}
    basis = input_basis(root)
    if resume:
        checkpoint = read(output / 'search_checkpoint.json')
        if checkpoint['basis'] != basis or checkpoint['proposals'] != proposals:
            raise ValueError('Export retry inputs, poses or frozen code changed')
        if not any(row['static_pass'] for row in checkpoint['records']):
            raise ValueError('Numerically failed searches are not export retries')
    else:
        validated = []
        for pose in proposals:
            if (not isinstance(pose, dict) or set(pose) != {'candidate_id', 'A_to_B_R', 'A_to_B_t_mm'}
                    or pose['candidate_id'] not in lookup):
                raise ValueError('Poses must reference a current candidate')
            validated.append(validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm']))

        def evaluate(mesh):
            records = [None] * len(proposals)
            for identity in dict.fromkeys(pose['candidate_id'] for pose in proposals):
                evaluator = autonomous.Evaluator(mesh, fixed, lookup[identity])
                for index, (pose, transform) in enumerate(zip(proposals, validated)):
                    if pose['candidate_id'] == identity:
                        records[index] = dict(pose, **evaluator.evaluate(*transform))
                del evaluator
                release_preparation(mesh, fixed)
            return records

        records = evaluate(moving)
        baseline, _ = load_A(root)
        baseline_records = evaluate(baseline)
        del baseline
        release_preparation()
        checkpoint = dict(basis=basis, proposals=proposals, records=records, baseline_records=baseline_records,
            relation_contract_hash=frozen['relation_contract_hash'])
        save(output / 'search_checkpoint.json', checkpoint)
    successes = [row for row in checkpoint['records'] if row['static_pass']]
    chosen = successes[0] if successes else checkpoint['records'][0]
    try:
        return finish_export(root, checkpoint, moving, fixed, lookup)
    except Exception as error:
        save(output / 'export_failure.json', dict(error_type=type(error).__name__,
            reason=str(error)[:1200], retryable_io_failure=isinstance(error, OSError) and bool(successes),
            checkpoint_sha256=digest(output / 'search_checkpoint.json')))
        raise


@contextmanager
def assembly_scope(context):
    global _ACTIVE, _PREPARATION
    import regions
    with _LOCK, objective.scope(objective.worker_binding(context.get('settings', {}))):
        if _ACTIVE or autonomous.SurfaceQuery is not OriginalQuery or autonomous.assemble is not OriginalAssemble:
            raise RuntimeError('Nested or unexpectedly rebound assembly scope')
        original_solid = regions.solid
        counters = dict(query_points=0, broadphase_pairs=0, exact_triangle_pairs=0)
        preparation = Preparation(context, original_solid, lambda mesh: BatchedQuery(mesh, counters),
            query_bytes=4 * 1024 ** 3)
        preparation.stats.update(batched_exact_queries=True, search_conclusions_cached=False)
        _ACTIVE = True
        _PREPARATION = preparation
        try:
            regions.solid, autonomous.SurfaceQuery, autonomous.assemble = preparation.solid, preparation.query, assemble
            yield preparation
        finally:
            regions.solid, autonomous.SurfaceQuery, autonomous.assemble = original_solid, OriginalQuery, OriginalAssemble
            preparation.stats.update(counters)
            preparation.close()
            _PREPARATION = None
            _ACTIVE = False
