import gc
import time

import numpy as np
import torch


PITCH = 1 / 1024


def closing(field):
    expanded = field.clone()
    for axis in range(3):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        expanded[tuple(first)] |= field[tuple(second)]
        expanded[tuple(second)] |= field[tuple(first)]
    result = expanded.clone()
    for axis in range(3):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        result[tuple(first)] &= expanded[tuple(second)]
        result[tuple(second)] &= expanded[tuple(first)]
        boundary = [slice(None)] * 3
        boundary[axis] = 0
        result[tuple(boundary)] = False
        boundary[axis] = -1
        result[tuple(boundary)] = False
    return result


def parity(events):
    return (torch.cumsum(torch.as_tensor(events, device='cuda'), dim=1, dtype=torch.int32) & 1).to(torch.uint8)


def active_cells(field, slab=8):
    count = 0
    for start in range(0, field.shape[0] - 1, slab):
        end = min(start + slab, field.shape[0] - 1)
        occupancy = torch.zeros((end - start, field.shape[1] - 1, field.shape[2] - 1),
            dtype=torch.uint8, device=field.device)
        for first in (0, 1):
            for second in (0, 1):
                for third in (0, 1):
                    occupancy += field[start + first:end + first,
                        second:field.shape[1] - 1 + second, third:field.shape[2] - 1 + third]
        count += int(((occupancy > 0) & (occupancy < 8)).sum().item())
    return count


def voxelize(mesh, pitch=PITCH, slab_rows=8, progress=None):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    lower = np.floor(mesh.bounds[0] / pitch) * pitch - 4 * pitch
    shape = np.ceil((mesh.bounds[1] - lower) / pitch).astype(int) + 4
    shape_tuple = tuple(int(value) for value in shape)
    grid_voxels = int(np.prod(shape))
    if grid_voxels * 12 > 20 * 2 ** 30:
        raise MemoryError('Conservative isolated allocation bound exceeds 20 GiB; no resolution change')
    votes = torch.zeros(shape_tuple, dtype=torch.uint8, device='cuda')
    valid_votes = torch.zeros_like(votes)
    definite_outside = torch.zeros(shape_tuple, dtype=torch.bool, device='cuda')
    intersector = RayMeshIntersector(mesh)
    axis_stats = []
    cpu_ray_seconds = 0.0
    started = time.monotonic()
    for axis in range(3):
        other = [index for index in range(3) if index != axis]
        axis_count = int(shape[axis])
        stats = dict(axis=axis, rays=int(shape[other[0]] * shape[other[1]]),
            odd_crossing_columns=0, hits=0)
        for start in range(0, int(shape[other[0]]), slab_rows):
            end = min(start + slab_rows, int(shape[other[0]]))
            first, second = np.meshgrid(
                lower[other[0]] + (np.arange(start, end) + .5) * pitch,
                lower[other[1]] + (np.arange(shape[other[1]]) + .5) * pitch, indexing='ij')
            ray_count = first.size
            origins = np.zeros((ray_count, 3))
            origins[:, other[0]], origins[:, other[1]] = first.ravel(), second.ravel()
            origins[:, axis] = lower[axis] - pitch
            directions = np.zeros_like(origins)
            directions[:, axis] = 1
            before = time.monotonic()
            hits, ray_indices, triangles = intersector.intersects_location(origins, directions, multiple_hits=True)
            cpu_ray_seconds += time.monotonic() - before
            counts = np.bincount(ray_indices, minlength=ray_count)
            odd = counts % 2 != 0
            stats['odd_crossing_columns'] += int(odd.sum())
            stats['hits'] += len(hits)
            events = np.zeros((ray_count, axis_count + 1), bool)
            positions = np.clip(np.ceil((hits[:, axis] - lower[axis]) / pitch - .5).astype(int), 0, axis_count)
            np.logical_xor.at(events, (ray_indices, positions), True)
            grid = parity(events[:, :axis_count])
            grid[torch.as_tensor(odd, device='cuda')] = 0
            grid = grid.reshape((end - start, int(shape[other[1]]), axis_count)).movedim(-1, axis)
            region = [slice(None)] * 3
            region[other[0]] = slice(start, end)
            region = tuple(region)
            votes[region] += grid
            plane_shape = (end - start, int(shape[other[1]]))
            valid = torch.as_tensor((~odd).reshape(plane_shape), device='cuda')
            clear = torch.as_tensor((counts == 0).reshape(plane_shape), device='cuda')
            expanded_shape = (*plane_shape, axis_count)
            valid_votes[region] += valid[..., None].expand(expanded_shape).movedim(-1, axis)
            definite_outside[region] |= clear[..., None].expand(expanded_shape).movedim(-1, axis)
            del events, grid, hits, ray_indices, triangles, positions, origins, directions, first, second, valid, clear
        torch.cuda.synchronize()
        axis_stats.append(stats)
        if progress:
            progress(dict(stage='axis_complete', **stats, seconds=time.monotonic() - started))
    filled = torch.empty(shape_tuple, dtype=torch.bool, device='cuda')
    disagreement = 0
    for start in range(0, shape_tuple[0], slab_rows):
        region = slice(start, min(start + slab_rows, shape_tuple[0]))
        current = votes[region]
        disagreement += int(((current == 1) | (current == 2)).sum().item())
        filled[region] = (current > 0) & (current * 2 >= valid_votes[region]) & (~definite_outside[region])
    before_closing = int(filled.sum().item())
    del votes, valid_votes, definite_outside, current
    closed = closing(filled)
    del filled
    cells = active_cells(closed)
    after_closing = int(closed.sum().item())
    result = closed.cpu().numpy()
    del closed, intersector
    gc.collect()
    torch.cuda.synchronize()
    stats = dict(pitch_native=pitch, shape=shape.tolist(), lower=lower.tolist(), axes=axis_stats,
        disagreement_voxels=disagreement, majority_material_voxels=before_closing,
        after_one_voxel_seam_closing=after_closing, active_cells=cells,
        cpu_ray_seconds=cpu_ray_seconds, seconds=time.monotonic() - started,
        method='Original CPU Embree intersections; batched CUDA parity/votes; exact 6-neighbor closing with zero border',
        ray_backend_changed=False, generation_or_geometric_optimization=False)
    return result, lower, stats
