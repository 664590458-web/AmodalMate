from contextlib import contextmanager
import gc
import time
from unittest.mock import patch

import numpy as np
from scipy.ndimage import binary_closing, generate_binary_structure

from common import digest, read, save
import gpu_solid_v1
from solid_compaction_v1 import finalize as compact_solid


PITCH = 1 / 1024
MAX_GRID_VOXELS = 512_000_000
MAX_ACTIVE_CELLS = 24_000_000


class MeshWorkloadRequiresReview(RuntimeError):
    pass


def check_workload(root, **measurements):
    heavy = (measurements.get('grid_voxels', 0) > MAX_GRID_VOXELS
        or measurements.get('active_cells', 0) > MAX_ACTIVE_CELLS)
    report = dict(measurements, requires_specialist_review=heavy, geometry_acceptance=False,
        thresholds_are_computational_only=True,
        limits=dict(grid_voxels=MAX_GRID_VOXELS, active_cells=MAX_ACTIVE_CELLS),
        next_action='TRELLIS: inspect fragmentation/multilayers with MM and mesh views; propose supported mesh repair using existing novel/known tools. No automatic decimation, resolution reduction or component deletion.')
    save(root / 'mesh_workload.json', report)
    if heavy:
        raise MeshWorkloadRequiresReview('MESH_WORKLOAD_REQUIRES_REVIEW: see mesh_workload.json; geometry unassessed, not rejected')


def active_cells(filled):
    count = 0
    for offset in range(0, filled.shape[0] - 1, 8):
        end = min(offset + 8, filled.shape[0] - 1)
        occupancy = np.zeros((end - offset, filled.shape[1] - 1, filled.shape[2] - 1), dtype=np.uint8)
        for first in (0, 1):
            for second in (0, 1):
                for third in (0, 1):
                    occupancy += filled[offset + first:end + first,
                        second:filled.shape[1] - 1 + second, third:filled.shape[2] - 1 + third]
        count += int(((occupancy > 0) & (occupancy < 8)).sum())
    return count


def voxelize(mesh, root, scale, intersector_factory=None):
    if intersector_factory is None:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        intersector_factory = RayMeshIntersector
    lower = np.floor(mesh.bounds[0] / PITCH) * PITCH - 4 * PITCH
    shape = np.ceil((mesh.bounds[1] - lower) / PITCH).astype(int) + 4
    grid_voxels = int(np.prod(shape))
    check_workload(root, grid_voxels=grid_voxels, shape=shape.tolist())
    votes = np.zeros(tuple(shape), np.uint8)
    valid_votes = np.zeros(tuple(shape), np.uint8)
    definite_outside = np.zeros(tuple(shape), bool)
    intersector = intersector_factory(mesh)
    axis_stats = []
    for axis in range(3):
        other = [index for index in range(3) if index != axis]
        first, second = np.meshgrid(lower[other[0]] + (np.arange(shape[other[0]]) + .5) * PITCH,
            lower[other[1]] + (np.arange(shape[other[1]]) + .5) * PITCH, indexing='ij')
        ray_count, axis_count = first.size, int(shape[axis])
        origins = np.zeros((ray_count, 3))
        origins[:, other[0]], origins[:, other[1]] = first.ravel(), second.ravel()
        origins[:, axis] = lower[axis] - PITCH
        directions = np.zeros_like(origins)
        directions[:, axis] = 1
        hits, ray_indices, unused = intersector.intersects_location(origins, directions, multiple_hits=True)
        counts = np.bincount(ray_indices, minlength=ray_count)
        odd = counts % 2 != 0
        axis_stats.append(dict(axis=axis, rays=ray_count, odd_crossing_columns=int(odd.sum()), hits=len(hits)))
        events = np.zeros((ray_count, axis_count + 1), bool)
        positions = np.clip(np.ceil((hits[:, axis] - lower[axis]) / PITCH - .5).astype(int), 0, axis_count)
        np.logical_xor.at(events, (ray_indices, positions), True)
        grid = np.cumsum(events[:, :axis_count], axis=1, dtype=np.uint8) & 1
        grid[odd] = 0
        grid = grid.reshape((int(shape[other[0]]), int(shape[other[1]]), axis_count))
        votes += np.moveaxis(grid, -1, axis)
        valid_plane = (~odd).reshape(int(shape[other[0]]), int(shape[other[1]]))
        clear_plane = (counts == 0).reshape(valid_plane.shape)
        valid_votes += np.moveaxis(np.broadcast_to(valid_plane[..., None], (*valid_plane.shape, axis_count)), -1, axis)
        definite_outside |= np.moveaxis(np.broadcast_to(clear_plane[..., None], (*clear_plane.shape, axis_count)), -1, axis)
        del events, grid, hits, ray_indices, first, second, origins, directions, unused
        gc.collect()
    disagreed = int(((votes == 1) | (votes == 2)).sum())
    filled = (votes > 0) & (votes * 2 >= valid_votes) & (~definite_outside)
    before_closing = int(filled.sum())
    del votes, valid_votes, definite_outside
    filled = binary_closing(filled, structure=generate_binary_structure(3, 1), iterations=1)
    stats = dict(pitch_native=PITCH, pitch_mm=PITCH * scale, shape=shape.tolist(), lower=lower.tolist(), axes=axis_stats,
        disagreement_voxels=disagreed, majority_material_voxels=before_closing,
        after_one_voxel_seam_closing=int(filled.sum()),
        method='majority of valid even-crossing axes; odd columns abstain; inside wins ties; any zero-crossing column vetoes inside',
        closing_iterations=1, closing_connectivity=6, GT_B_or_image_pose_used=False, source_is_pre_remesh=True)
    return filled, lower, stats


def prepare_voxels(root):
    return gpu_solid_v1.prepare_voxels(root)


def prepare_voxels_cpu_reference(root):
    import trimesh
    started = time.monotonic()
    source = root / 'outputs/official_geometry_standard/G4/raw.npz'
    output = root / 'outputs/solid_repair_v2'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'raw.npz').exists() or (output / 'filled_voxels.npz').exists():
        raise ValueError('Fresh solid attempt required; no unbound historical voxel reuse')
    with np.load(source, allow_pickle=False) as arrays:
        mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    filled, lower, stats = voxelize(mesh, root, scale)
    stats['source_sha256'] = digest(source)
    cells = active_cells(filled)
    check_workload(root, grid_voxels=filled.size, shape=list(filled.shape), active_cells=cells,
        triangle_upper_bound=cells * 5, intermediate_extraction_skipped=True)
    np.savez_compressed(output / 'filled_voxels.npz', packed=np.packbits(filled.ravel()), shape=np.asarray(filled.shape), lower=lower)
    save(output / 'voxelization.json', stats)
    save(output / 'repair.json', dict(status='voxels_prepared_final_extraction_pending',
        method='Original 1024-grid valid-axis parity vote and one-voxel seam closure; single final float64 extraction',
        source_sha256=stats['source_sha256'], fixed_scale_mm_per_model_unit=scale, pitch_mm=PITCH * scale,
        voxelization=stats, seconds=time.monotonic() - started, GT_B_or_image_pose_used=False,
        requires_channel_validation=True, GLB_units='metres', intermediate_extraction_skipped=True))


def compact_authored_solid(root):
    import trimesh
    output = root / 'outputs/solid_repair_final'
    source = output / 'raw.npz'
    if source.is_symlink() or not source.is_file():
        raise ValueError('Fresh authored solid must be a regular native mesh')
    with np.load(source, allow_pickle=False) as arrays:
        mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    inherited = root / 'cache/inherited_compaction_metadata'
    for name in ('compaction.json', 'compaction_work', 'pre_compaction', 'frozen_repair.json', 'repair.json'):
        path = output / name
        if path.is_symlink():
            raise ValueError('Inherited compaction metadata cannot be a symlink')
        if path.exists():
            inherited.mkdir(parents=True, exist_ok=True)
            path.rename(inherited / name)
    if not mesh.is_volume or np.any(mesh.area_faces <= 0):
        save(output / 'compaction.json', dict(applied=False, reason='Authored mesh is not a valid solid; independent inspection required'))
        return
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive fixed physical scale required')
    model = root / 'models/A_solid_repaired_final.glb'
    model.parent.mkdir(parents=True, exist_ok=True)
    mesh.apply_scale(scale * .001)
    mesh.export(model)
    del mesh
    gc.collect()
    save(output / 'repair.json', dict(method='Current specialist-authored solid; optional independent preservation compaction',
        source_sha256=digest(source), model_sha256=digest(model),
        fixed_scale_mm_per_model_unit=scale, independent_stage_review_required=True))
    compact_solid(root)


@contextmanager
def scope():
    gpu_solid_v1.ensure_lock()
    import stage_worker
    original_load = stage_worker.load

    def load(name, filename):
        module = original_load(name, filename)
        if name == 'four_legacy_stage_worker':
            legacy_load = module.load

            def pipeline_load(identity, path):
                loaded = legacy_load(identity, path)
                if identity == 'supervisor_pipeline':
                    original_repair = loaded.repair

                    def repair():
                        import repair_solid_v2
                        with patch.object(repair_solid_v2, 'main', lambda: prepare_voxels(loaded.ROOT)):
                            result = original_repair()
                        compact_solid(loaded.ROOT)
                        return result
                    loaded.repair = repair
                return loaded

            module.load = pipeline_load
        return module

    with patch.object(stage_worker, 'load', load):
        yield
