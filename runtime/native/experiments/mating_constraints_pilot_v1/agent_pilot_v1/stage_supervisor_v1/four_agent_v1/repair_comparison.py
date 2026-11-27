import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import trimesh

from common import PROJECT, digest, load
from regions import change_check, solid
from inspection_cache_v1 import difference_volume, mesh_check


def inspect_repair(root, region, output):
    from adapters import load_A, model_hash
    original, scale = load_A(root)
    after, _ = load_A(root, repaired=True)
    checked = change_check(original, after, region, model_hash(root))
    baseline_path = root / 'inputs/comparison_before.npz'
    before = original
    if baseline_path.exists():
        arrays = np.load(baseline_path, allow_pickle=False)
        before = trimesh.Trimesh(arrays['vertices'] * scale, arrays['faces'], process=False)
    before_solid, after_solid = solid(before), solid(after)
    evidence = dict(before_volume_mm3=float(before_solid.volume()), after_volume_mm3=float(after_solid.volume()),
        removed_mm3=difference_volume(before_solid, after_solid),
        added_mm3=difference_volume(after_solid, before_solid),
        before_bounds_mm=before.bounds.tolist(), after_bounds_mm=after.bounds.tolist(),
        baseline_source='retained_version' if baseline_path.exists() else 'accepted_solid',
        baseline_sha256=digest(baseline_path if baseline_path.exists() else root / 'outputs/solid_repair_final/raw.npz'),
        after_sha256=digest(root / 'outputs/stage_repair/repaired.npz'),
        region_check=checked, semantic_preservation_not_certified=True,
        assembly_benefit='not_measured_until_actual_assembly', independent_inspection=True)
    contract = region.get('repair_plan', {}).get('structure_contract')
    if contract is not None:
        from structure_guard import inspect_structure
        previous = before if baseline_path.exists() else None
        from geometry_preparation_v1 import mesh_key
        evidence['structure_guard'] = mesh_check('structure_guard', original, after,
            dict(contract=contract, previous=mesh_key(previous)[0] if previous is not None else None),
            lambda: inspect_structure(original, after, contract, previous=previous))
    renderer = load('v1_comparison_renderer', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    bounds = np.array([np.minimum(before.bounds[0], after.bounds[0]), np.maximum(before.bounds[1], after.bounds[1])])
    board = Image.new('RGB', (768, 560), 'white')
    for row, (label, mesh) in enumerate((('Before repair / retained baseline', before), ('After repair', after))):
        ImageDraw.Draw(board).text((10, row * 280 + 4), label, fill='black')
        for column, angles in enumerate(([0, 0, 0], [0, 90, 0], [25, 35, 0])):
            camera = dict(frame=Rotation.from_euler('xyz', angles, degrees=True).as_matrix().tolist(),
                center_mm=bounds.mean(0).tolist(), span_mm=float(np.linalg.norm(np.ptp(bounds, axis=0)) * 1.1), resolution=256)
            image = renderer.render(mesh.vertices, mesh.faces, camera)[0]
            board.paste(Image.fromarray(image), (column * 256, row * 280 + 24))
    filename = output / 'repair_comparison.jpg'
    board.save(filename, quality=90)
    evidence['same_camera_comparison'] = str(filename)
    return evidence
