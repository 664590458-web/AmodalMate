import argparse
import os
import sys
from pathlib import Path

from config import read, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = read(parser.parse_args().job)
    root, output = Path(job['root']), Path(job['destination'])
    cache = root / 'cache/independent_inspection'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(cache)
    from checks import MESH_PATHS, inspect_stage, mesh_evidence
    result = inspect_stage(root, job['stage'], output, job['process_ok'])
    if job['stage'] == 'candidates' and result['checks'].get('supported_A_candidates'):
        preview = output / 'A_candidate_geometry'
        preview.mkdir(exist_ok=True)
        mesh_evidence(root / 'outputs/solid_repair_final/raw.npz', root, preview)
        result['media'].append(str(preview / 'mesh_views.jpg'))
    if job['stage'] in MESH_PATHS and result['checks'].get('finite_mesh'):
        import numpy as np
        from PIL import Image
        from scipy.spatial.transform import Rotation
        from paths import LIBRARY, load
        arrays = np.load(root / 'outputs' / MESH_PATHS[job['stage']], allow_pickle=False)
        vertices, faces = arrays['vertices'], arrays['faces']
        center = (vertices.min(0) + vertices.max(0)) / 2
        span = float(np.linalg.norm(np.ptp(vertices, axis=0)) * 1.1)
        renderer = sys.modules['stage_preview_renderer']
        board = Image.new('RGB', (1152, 768), 'white')
        for index, angles in enumerate([[0, 0, 0], [0, 180, 0], [90, 0, 0], [-90, 0, 0], [25, 35, 0], [25, 215, 0]]):
            camera = dict(frame=Rotation.from_euler('xyz', angles, degrees=True).as_matrix().tolist(),
                center_mm=center.tolist(), span_mm=span, resolution=384)
            image = renderer.render(vertices, faces, camera)[0]
            board.paste(Image.fromarray(image), ((index % 3) * 384, (index // 3) * 384))
        board.save(output / 'opposed_views.jpg', quality=90)
        result['media'].append(str(output / 'opposed_views.jpg'))
    if job['stage'] == 'assembly':
        evidence = result.get('evidence', {})
        if 'all_records' in evidence:
            evidence['record_count'] = len(evidence.pop('all_records'))
            evidence['feasible_pose_count'] = len(evidence.get('feasible_poses', []))
            evidence['feasible_poses'] = evidence.get('feasible_poses', [])[:16]
    save(output / 'inspection.json', result, replace=True)


if __name__ == '__main__':
    main()
