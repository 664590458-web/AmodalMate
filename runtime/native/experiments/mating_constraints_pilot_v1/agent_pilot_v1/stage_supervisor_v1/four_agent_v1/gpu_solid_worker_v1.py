from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import ctypes
import os
from pathlib import Path
import signal
import time
import traceback

from common import digest, read, save
from gpu_solid_v1 import validate_job


def main(path):
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent:
        raise RuntimeError('Solid GPU worker parent changed')
    job = validate_job(path)
    root = Path(job['root'])
    output = root / 'outputs/solid_repair_v2'
    try:
        import numpy as np
        import torch
        import trimesh
        from gpu_solid_core_v1 import voxelize
        if os.environ.get('CUDA_VISIBLE_DEVICES') != job['policy']['gpu_uuid']:
            raise PermissionError('GPU solid worker device differs from frozen job')
        torch.set_num_threads(job['policy']['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(job['policy']['torch_memory_fraction'])
        torch.cuda.reset_peak_memory_stats()
        if (output / 'gpu_started.json').exists():
            raise RuntimeError('No automatic GPU operation replay')
        save(output / 'gpu_started.json', dict(at=time.time(), pid=os.getpid(), policy=job['policy']))
        source = root / 'outputs/official_geometry_standard/G4/raw.npz'
        with np.load(source, allow_pickle=False) as arrays:
            mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
        started = time.monotonic()
        filled, lower, stats = voxelize(mesh, pitch=job['policy']['pitch_native'],
            slab_rows=job['policy']['slab_rows'], progress=lambda record: save(output / 'gpu_progress.json', record))
        if stats['active_cells'] > job['policy']['active_cell_limit']:
            raise RuntimeError('MeshWorkloadRequiresReview: active-cell extraction limit exceeded; no geometry accepted')
        scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
        np.savez_compressed(output / 'filled_voxels.npz', packed=np.packbits(filled.ravel()),
            shape=np.asarray(filled.shape), lower=lower)
        stats.update(pitch_mm=job['policy']['pitch_native'] * scale, source_sha256=job['source_sha256'],
            backend='gpu_parity_solid_v1', gpu_uuid=job['policy']['gpu_uuid'],
            peak_torch_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        save(output / 'voxelization.json', stats)
        save(output / 'repair.json', dict(status='voxels_prepared_final_extraction_pending',
            method='Original 1024-grid valid-axis parity vote and one-voxel seam closure; CUDA integer/bool grid acceleration; single final float64 extraction',
            source_sha256=digest(source), fixed_scale_mm_per_model_unit=scale,
            pitch_mm=job['policy']['pitch_native'] * scale, voxelization=stats,
            seconds=time.monotonic() - started, GT_B_or_image_pose_used=False,
            requires_channel_validation=True, GLB_units='metres', intermediate_extraction_skipped=True,
            geometry_accepted=False))
        print('GPU_SOLID_VOXELS_READY', flush=True)
    except Exception as error:
        save(output / 'gpu_failure.json', dict(error_type=type(error).__name__, reason=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    main(parser.parse_args().job)
