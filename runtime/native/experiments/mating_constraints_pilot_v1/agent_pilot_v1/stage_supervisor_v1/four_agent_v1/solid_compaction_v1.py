import gc
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import time

import manifold3d
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from common import digest, object_hash, read, save

IMPLEMENTATION_SHA256 = digest(Path(__file__))
MANIFOLD_VERSION = importlib.metadata.version('manifold3d')


MAX_SURFACE_ERROR_MM = 1e-6
MAX_CHANGED_VOLUME_MM3 = 1e-6
MAX_RELATIVE_CHANGED_VOLUME = 1e-6
MINIMUM_FACES = 100000
VERSION = 'layered_solid_validation_v2'


def manifold(mesh):
    return manifold3d.Manifold(manifold3d.Mesh64(
        np.array(mesh.vertices, dtype=np.float64, order='C', copy=True),
        np.array(mesh.faces, dtype=np.uint64, order='C', copy=True)))


def mesh_from_solid(solid):
    converted = solid.to_mesh64()
    return trimesh.Trimesh(converted.vert_properties[:, :3], converted.tri_verts, process=False)


def load_mesh(path):
    with np.load(path, allow_pickle=False) as arrays:
        return trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)


def write_mesh(path, mesh):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, vertices=mesh.vertices, faces=mesh.faces)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def mesh_hash(mesh):
    checksum = hashlib.sha256()
    for array in (mesh.vertices, mesh.faces):
        values = np.ascontiguousarray(array)
        checksum.update(str((values.dtype.str, values.shape)).encode())
        checksum.update(memoryview(values).cast('B'))
    return checksum.hexdigest()


def policy():
    return dict(version=VERSION, implementation_sha256=IMPLEMENTATION_SHA256,
        manifold_version=MANIFOLD_VERSION,
        trimesh_version=trimesh.__version__, numpy_version=np.__version__,
        surface_error_limit_mm=MAX_SURFACE_ERROR_MM, baseline_volume_mm3=MAX_CHANGED_VOLUME_MM3,
        relative_volume_limit=MAX_RELATIVE_CHANGED_VOLUME)


def volume_limit(area_mm2, volume_mm3, surface_mm):
    values = np.asarray([area_mm2, volume_mm3, surface_mm], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Finite positive area, volume and surface bound required')
    return float(min(max(MAX_CHANGED_VOLUME_MM3, area_mm2 * surface_mm),
        volume_mm3 * MAX_RELATIVE_CHANGED_VOLUME))


class Checkpoint:
    def __init__(self, directory, basis):
        self.directory = Path(directory) / object_hash(basis) if directory is not None else None
        self.data = dict(basis=basis, steps={}, timings_seconds={})
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / 'checkpoint.json'
            if self.path.exists():
                self.data = read(self.path)
                if self.data.get('basis') != basis:
                    raise ValueError('Compaction checkpoint identity mismatch')
        self.hits = []

    def persist(self):
        if self.directory is not None:
            save(self.path, self.data)

    def step(self, name, function):
        if name in self.data['steps']:
            self.hits.append(name)
            return self.data['steps'][name]
        started = time.monotonic()
        result = function()
        self.data['steps'][name] = result
        self.data['timings_seconds'][name] = time.monotonic() - started
        self.persist()
        return result

    def candidate(self):
        if 'candidate' not in self.data:
            return None
        path = self.directory / 'candidate.npz'
        if not path.is_file() or digest(path) != self.data['candidate']['sha256']:
            raise ValueError('Compaction candidate checksum mismatch; no cached acceptance permitted')
        self.hits.append('candidate')
        return load_mesh(path)

    def store_candidate(self, mesh):
        if self.directory is not None:
            path = self.directory / 'candidate.npz'
            write_mesh(path, mesh)
            self.data['candidate'] = dict(sha256=digest(path), faces=len(mesh.faces), vertices=len(mesh.vertices))
            self.persist()


def component_metrics(mesh):
    vertices, faces = mesh.vertices, mesh.faces
    index_type = np.int32 if len(vertices) < np.iinfo(np.int32).max else np.int64
    starts = np.empty(len(faces) * 2, dtype=index_type)
    ends = np.empty_like(starts)
    starts[:len(faces)], starts[len(faces):] = faces[:, 0], faces[:, 1]
    ends[:len(faces)], ends[len(faces):] = faces[:, 1], faces[:, 2]
    graph = coo_matrix((np.ones(len(starts), dtype=np.bool_), (starts, ends)),
        shape=(len(vertices), len(vertices))).tocsr()
    del starts, ends
    count, labels = connected_components(graph, directed=False)
    del graph
    vertex_counts = np.bincount(labels, minlength=count)
    lower, upper = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    for axis in range(3):
        np.minimum.at(lower[:, axis], labels, vertices[:, axis])
        np.maximum.at(upper[:, axis], labels, vertices[:, axis])
    centers = (lower + upper) / 2
    face_counts, volumes, areas = np.zeros(count, dtype=np.int64), np.zeros(count), np.zeros(count)
    for offset in range(0, len(faces), 131072):
        triangles = faces[offset:offset + 131072]
        groups = labels[triangles[:, 0]]
        points = vertices[triangles]
        crosses = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        face_counts += np.bincount(groups, minlength=count)
        volumes += np.bincount(groups, weights=np.einsum('ij,ij->i', points[:, 0] - centers[groups], crosses) / 6,
            minlength=count)
        areas += np.bincount(groups, weights=np.linalg.norm(crosses, axis=1) / 2, minlength=count)
    used = face_counts > 0
    genus = 1 - (vertex_counts[used] - face_counts[used] / 2) / 2
    if not np.equal(genus, np.rint(genus)).all():
        raise ValueError('Component Euler characteristic is not that of a closed orientable mesh')
    return dict(bounds=np.column_stack((lower[used], upper[used])).tolist(),
        genus=genus.astype(np.int64).tolist(), volume=volumes[used].tolist(), area=areas[used].tolist())


def component_check(original, candidate, scale, surface_mm, cache=None):
    if not isinstance(original, trimesh.Trimesh):
        original = mesh_from_solid(original)
    if not isinstance(candidate, trimesh.Trimesh):
        candidate = mesh_from_solid(candidate)
    before = cache.step('original_component_metrics', lambda: component_metrics(original)) if cache else component_metrics(original)
    after = cache.step('candidate_component_metrics', lambda: component_metrics(candidate)) if cache else component_metrics(candidate)
    if len(before['genus']) != len(after['genus']):
        return dict(passed=False, reason='Connected component count changed', before=len(before['genus']), after=len(after['genus']))
    original_boxes, candidate_boxes = np.asarray(before['bounds']), np.asarray(after['bounds'])
    numerical = np.finfo(float).eps * max(1., float(np.abs(original_boxes).max())) * 64
    radius = surface_mm / scale + numerical
    tree = cKDTree(candidate_boxes)
    used = set()
    for index, genus in enumerate(before['genus']):
        matches = tree.query_ball_point(original_boxes[index], radius, p=np.inf)
        matches = [identity for identity in matches if identity not in used and after['genus'][identity] == genus]
        if len(matches) != 1:
            return dict(passed=False, reason='Component correspondence or hole topology ambiguous', component=index)
        identity = matches[0]
        used.add(identity)
        limit = volume_limit(before['area'][index] * scale ** 2, abs(before['volume'][index]) * scale ** 3, surface_mm)
        change = abs(after['volume'][identity] - before['volume'][index]) * scale ** 3
        if not np.isfinite(change) or change > limit:
            return dict(passed=False, reason='Local component volume changed beyond preservation bound', component=index,
                changed_mm3=float(change), limit_mm3=limit)
    return dict(passed=True, components=len(before['genus']), component_deletion=False,
        per_component_genus_preserved=True, implementation='sparse_connectivity_chunked_component_metrics')


def difference_volume(first, second, scale):
    difference = first - second
    if difference.status() != manifold3d.Error.NoError:
        raise ValueError('Material difference failed; no acceptance inferred')
    value = abs(float(difference.volume())) * scale ** 3
    if not np.isfinite(value):
        raise ValueError('Nonfinite material difference')
    return value


def reduce_mesh(mesh, scale, checkpoint=None, source_sha256=None):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive fixed physical scale required')
    started = time.monotonic()
    basis = dict(source_sha256=source_sha256 or mesh_hash(mesh), scale=scale, policy=policy())
    cache = Checkpoint(checkpoint, basis)
    record = dict(applied=False, before_faces=len(mesh.faces), before_vertices=len(mesh.vertices),
        surface_error_limit_mm=min(MAX_SURFACE_ERROR_MM, scale / 1024 / 1000),
        backend='Manifold64 tolerance-bounded simplification', component_deletion=False,
        hole_filling=False, scale_changed=False, GT_B_used=False, policy=basis['policy'])

    def finish(result, reason):
        record.update(reason=reason, timings_seconds=dict(cache.data['timings_seconds']),
            checkpoint_hits=list(cache.hits), invocation_seconds=time.monotonic() - started,
            next_action='independent_stage_review' if record['applied'] else 'retain_original_and_review_solid_separately',
            geometry_acceptance=False)
        cache.data['result'] = dict(record)
        cache.persist()
        return result, record

    cached_mesh = cache.candidate()
    if 'result' in cache.data:
        record = dict(cache.data['result'])
        record.update(checkpoint_hits=cache.hits + ['result'], invocation_seconds=time.monotonic() - started)
        if record['applied'] and cached_mesh is None:
            raise ValueError('Accepted compaction checkpoint has no verified candidate')
        return cached_mesh if record['applied'] else None, record
    prepare_started = time.monotonic()
    original = manifold(mesh)
    if original.status() != manifold3d.Error.NoError or original.is_empty() or original.volume() <= 0:
        raise ValueError('Compaction requires an already valid nonempty solid')
    cache.data['timings_seconds']['prepare_original_latest'] = time.monotonic() - prepare_started
    surface = record['surface_error_limit_mm']
    tolerance = max(original.get_tolerance(), surface / scale)
    record['effective_tolerance_mm'] = tolerance * scale
    if tolerance * scale > surface * (1 + 1e-12):
        return finish(None, 'Native numerical tolerance exceeds physical preservation bound')
    record['changed_volume_limit_mm3'] = volume_limit(original.surface_area() * scale ** 2,
        original.volume() * scale ** 3, surface)
    if cached_mesh is None:
        simplify_started = time.monotonic()
        candidate = original.simplify(tolerance)
        if candidate.status() != manifold3d.Error.NoError or candidate.is_empty():
            return finish(None, 'Simplified solid invalid')
        record.update(after_faces=candidate.num_tri(), after_vertices=candidate.num_vert(),
            face_reduction_fraction=1 - candidate.num_tri() / original.num_tri())
        if candidate.num_tri() >= original.num_tri():
            return finish(None, 'No face reduction')
        cached_mesh = mesh_from_solid(candidate)
        cache.store_candidate(cached_mesh)
        cache.data['timings_seconds']['simplify_and_save'] = time.monotonic() - simplify_started
        cache.persist()
    else:
        candidate = manifold(cached_mesh)
        if candidate.status() != manifold3d.Error.NoError or candidate.is_empty():
            raise ValueError('Saved candidate is not a valid solid')
        record.update(after_faces=len(cached_mesh.faces), after_vertices=len(cached_mesh.vertices),
            face_reduction_fraction=1 - len(cached_mesh.faces) / len(mesh.faces))
    bounds_error = cache.step('bounds', lambda: float(np.max(np.abs(
        np.asarray(candidate.bounding_box()) - np.asarray(original.bounding_box())))) * scale)
    record['bounds_error_mm'] = bounds_error
    if not np.isfinite(bounds_error) or bounds_error > surface:
        return finish(None, 'Bounds preservation failed before material differences')
    components = cache.step('components', lambda: component_check(mesh, cached_mesh, scale, surface, cache))
    record.update(component_check=components, same_topology=components['passed'])
    if not components['passed']:
        return finish(None, 'Local topology/material preservation failed before material differences')
    removed = cache.step('removed_mm3', lambda: difference_volume(original, candidate, scale))
    record['removed_mm3'] = removed
    if removed > record['changed_volume_limit_mm3']:
        return finish(None, 'Removed material exceeds bound; added-material Boolean unnecessary')
    added = cache.step('added_mm3', lambda: difference_volume(candidate, original, scale))
    record.update(added_mm3=added, changed_mm3=removed + added)
    if removed + added > record['changed_volume_limit_mm3']:
        return finish(None, 'Bidirectional material preservation failed')
    del original, candidate
    gc.collect()
    valid = cache.step('mesh_integrity', lambda: bool(np.isfinite(cached_mesh.vertices).all()
        and cached_mesh.is_volume and np.all(cached_mesh.area_faces > 0)))
    if not valid:
        return finish(None, 'Simplified mesh has invalid topology or degenerate faces')
    record['applied'] = True
    return finish(cached_mesh, 'Layered material/topology preservation checks passed')


def atomic_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.compaction-tmp')
    with source.open('rb') as incoming, temporary.open('wb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    temporary.replace(target)


def finish_commit(root, transaction):
    output = root / 'outputs/solid_repair_final'
    for entry in transaction['files']:
        target = root / entry['target']
        staged = root / entry['staged']
        backup = output / 'pre_compaction' / target.name
        if target.is_file() and digest(target) == entry['after_sha256']:
            if not backup.is_file() or digest(backup) != entry['before_sha256']:
                raise ValueError('Missing original during compaction commit recovery')
            continue
        if not target.is_file() or digest(target) != entry['before_sha256']:
            raise ValueError('Compaction commit target changed; explicit recovery required')
        if not staged.is_file() or digest(staged) != entry['after_sha256']:
            raise ValueError('Compaction commit staged file changed')
        if backup.exists():
            if digest(backup) != entry['before_sha256']:
                raise ValueError('Compaction backup changed')
        else:
            atomic_copy(target, backup)
        atomic_copy(staged, target)
    save(output / 'compaction.json', transaction['record'])
    save(output / 'frozen_repair.json', dict(files={name: digest(output / name)
        for name in ('raw.npz', 'repair.json', 'compaction.json')}))


def finalize(root):
    root = Path(root)
    started = time.monotonic()
    output = root / 'outputs/solid_repair_final'
    source = output / 'raw.npz'
    transaction_path = output / 'compaction_work/commit.json'
    if transaction_path.exists():
        transaction = read(transaction_path)
        if transaction['policy'] != policy():
            raise ValueError('Compaction commit belongs to a different implementation')
        finish_commit(root, transaction)
        return
    if (output / 'compaction.json').exists():
        record = read(output / 'compaction.json')
        if record.get('policy') != policy() or record.get('source_sha256') != digest(source) or record['applied']:
            raise ValueError('Historical compaction is immutable; fresh solid output required')
        return
    original_hash = digest(source)
    mesh = load_mesh(source)
    if len(mesh.faces) < MINIMUM_FACES:
        save(output / 'compaction.json', dict(applied=False, reason='Already small', faces=len(mesh.faces),
            policy=policy(), source_sha256=original_hash))
        return
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    candidate, record = reduce_mesh(mesh, scale, output / 'compaction_work', original_hash)
    del mesh
    gc.collect()
    record.update(source_sha256=original_hash, seconds=time.monotonic() - started)
    if candidate is None:
        save(output / 'compaction.json', record)
        return
    work = output / 'compaction_work'
    export_path = work / 'candidate.glb'
    export_started = time.monotonic()
    exported = candidate.copy()
    exported.apply_scale(scale * .001)
    exported.export(export_path)
    del exported
    loaded = trimesh.load(export_path, force='mesh', process=False)
    valid_export = bool(loaded.is_volume and np.all(loaded.area_faces > 0))
    if valid_export:
        box = trimesh.creation.box(extents=loaded.extents * 4)
        axis = int(np.argmax(loaded.extents))
        center = loaded.bounds.mean(0)
        center[axis] += box.extents[axis] / 2
        box.apply_translation(center)
        cut = trimesh.boolean.difference([loaded, box], engine='manifold')
        removed = trimesh.boolean.intersection([loaded, box], engine='manifold')
        error = abs(cut.volume + removed.volume - loaded.volume) / loaded.volume
        valid_export = bool(cut.is_volume and removed.is_volume and error < 1e-4)
        record['export_boolean_relative_error'] = float(error)
        del cut, removed
    del loaded
    record['export_valid'] = valid_export
    record['timings_seconds']['export_validation'] = time.monotonic() - export_started
    if not valid_export:
        save(output / 'compaction.json', dict(record, applied=False,
            next_action='retain_original_and_review_solid_separately', reason='Float32 export validation failed; original retained'))
        return
    counts = np.bincount(candidate.edges_unique_inverse)
    after = dict(vertices=len(candidate.vertices), faces=len(candidate.faces),
        boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()),
        watertight=bool(candidate.is_watertight), winding_consistent=bool(candidate.is_winding_consistent),
        is_volume=bool(candidate.is_volume))
    candidate_path = work / 'validated.npz'
    write_mesh(candidate_path, candidate)
    record.update(result_sha256=digest(candidate_path), result_model_sha256=digest(export_path),
        seconds=time.monotonic() - started, original_preserved=True, independent_stage_review_required=True)
    info = read(output / 'repair.json')
    info.update(after=after, model_sha256=digest(export_path), compaction=record,
        method=info['method'] + '; layered preservation-verified Manifold64 post-solid compaction')
    save(work / 'repair.json', info)
    pairs = ((source, candidate_path), (root / 'models/A_solid_repaired_final.glb', export_path),
        (output / 'repair.json', work / 'repair.json'))
    transaction = dict(policy=policy(), record=record, files=[dict(target=str(target.relative_to(root)),
        staged=str(staged.relative_to(root)), before_sha256=digest(target), after_sha256=digest(staged))
        for target, staged in pairs])
    save(transaction_path, transaction)
    finish_commit(root, transaction)
