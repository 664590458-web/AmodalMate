from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

from .storage import digest, read, save
from . import solid_preparation as policy
from .solid_local_mesh import apply_local, boolean_usable

RECORD = 'outputs/solid_repair_final/preparation.json'


def load_mesh(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('A regular retained mesh is required')
    with np.load(path, allow_pickle=False) as arrays:
        return arrays['vertices'], arrays['faces']


def execute(settings, delegate):
    root = Path(settings['root'])
    proposal = settings.get('solid_preparation')
    if not proposal or proposal.get('policy') != policy.binding():
        raise ValueError('Managed solid job lacks its frozen preparation proposal')
    source = root / policy.SOURCE
    if digest(source) != proposal['source_sha256']:
        raise ValueError('Retained cleanup changed before solid preparation')
    target = root / policy.OUTPUT
    if target.exists() or (root / RECORD).exists():
        raise ValueError('Solid preparation requires a fresh source-based attempt')
    vertices, faces = load_mesh(source)
    admission = boolean_usable(vertices, faces)
    record = dict(policy=policy.binding(), proposal=proposal, source_sha256=digest(source),
        source_attempt=proposal['source_attempt'], requested_route=proposal['route'], source_admission=admission,
        status='prepared', visual_acceptance=False, automatic_fallback=False)
    if admission['boolean_usable']:
        record['effective_route'] = 'preserve'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    elif proposal['route'] == 'local':
        record['effective_route'] = 'local'
        vertices, faces, changes = apply_local(vertices, faces, proposal)
        save(target.parent / 'local_changes.json', changes)
        admission = boolean_usable(vertices, faces)
        record['local_admission'] = admission
        if admission['boolean_usable']:
            np.savez_compressed(target, vertices=vertices, faces=faces)
        else:
            np.savez_compressed(target.parent / 'local_unaccepted.npz', vertices=vertices, faces=faces)
            record.update(status='needs_choice', reason='Selected local repair did not produce a Boolean-usable solid. '
                'Retained cleanup is unchanged; global must choose another supported repair or explicitly justified voxel fallback.')
    elif proposal['route'] == 'voxel':
        if not proposal.get('local_unsuitable_reason', '').strip():
            raise ValueError('Voxel fallback needs an explicit reason')
        record['effective_route'] = 'voxel'
        save(root / 'solid_preparation_pending.json', record)
        delegate(settings)
        if digest(source) != proposal['source_sha256']:
            raise ValueError('Voxel delegate modified its protected cleanup source')
        record['result_sha256'] = digest(target)
        save(root / RECORD, record)
        return
    else:
        record.update(effective_route='preserve', status='needs_choice',
            reason='Cleanup is not a Boolean-usable solid. No automatic caps or voxelization were applied. '
                'Global must choose an evidence-supported local repair or explicitly justified fallback.')
    if target.exists():
        import trimesh
        scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('A positive fixed physical scale is required')
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.apply_scale(scale * .001)
        model = root / 'models/A_solid_repaired_final.glb'
        model.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(model)
        record.update(result_sha256=digest(target), model_sha256=digest(model),
            fixed_scale_mm_per_model_unit=scale, GLB_units='metres', no_compaction=True)
        save(target.parent / 'repair.json', record)
    save(root / RECORD, record)
    save(root / 'worker_result.json', dict(completed=True, result=dict(solid_preparation=record)))


def render_comparison(root, record):
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from common import PROJECT, load
    renderer = load('stage_preview_renderer', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    before = load_mesh(root / policy.SOURCE)
    after = load_mesh(root / policy.OUTPUT)
    lower = np.minimum(before[0].min(0), after[0].min(0))
    upper = np.maximum(before[0].max(0), after[0].max(0))
    center, span = (lower + upper) / 2, float(np.linalg.norm(upper - lower) * 1.15)
    if not np.isfinite(span) or span <= 0:
        raise ValueError('Cannot render degenerate comparison bounds')
    cameras = [dict(frame=Rotation.from_euler('xyz', angles, degrees=True).as_matrix().tolist(),
        center_mm=center.tolist(), span_mm=span, resolution=384)
        for angles in ([0, 0, 0], [0, 90, 0], [25, 35, 0])]
    boards = {name: Image.new('RGB', (1152, 832), 'white') for name in ('shaded', 'silhouette')}
    for row, (label, mesh) in enumerate((('BEFORE accepted cleanup', before), ('AFTER prepared solid', after))):
        for board in boards.values():
            ImageDraw.Draw(board).text((8, row * 416 + 8), label, fill='black')
        for column, camera in enumerate(cameras):
            pixels, indices, depth = renderer.render(*mesh, camera)
            silhouette = np.full_like(pixels, 255)
            silhouette[indices >= 0] = 0
            for name, pixels in (('shaded', pixels), ('silhouette', silhouette)):
                boards[name].paste(Image.fromarray(pixels), (column * 384, row * 416 + 32))
    images = {}
    for name, board in boards.items():
        relative = 'outputs/solid_repair_final/comparison_' + name + '.png'
        board.save(root / relative)
        images[relative] = digest(root / relative)
    comparison = dict(policy=policy.binding(), source_sha256=digest(root / policy.SOURCE),
        result_sha256=digest(root / policy.OUTPUT), source_attempt=record['source_attempt'],
        source_artifact=record['proposal']['source_artifact'],
        effective_route=record['effective_route'], images=images, cameras=cameras,
        coordinate_units='native; identical before/after frame and scale', automatic_acceptance=False)
    save(root / policy.COMPARISON, comparison)
    return comparison


def inspect(settings, delegate):
    root = Path(settings['root'])
    record = read(root / RECORD)
    proposal = settings.get('solid_preparation')
    if (record['policy'] != policy.binding() or record['source_sha256'] != digest(root / policy.SOURCE)
            or proposal and proposal != record['proposal']):
        raise ValueError('Preparation source or proposal changed before independent inspection')
    if record['status'] == 'needs_choice':
        if (root / policy.OUTPUT).exists():
            raise ValueError('An incomplete preparation cannot advertise a final solid')
        save(root / 'inspection/receipt.json', dict(hard_pass=False, checks=dict(worker_completed=True,
            usable_solid_prepared=False), media=[], evidence=dict(solid_preparation=record)))
        return
    if record['result_sha256'] != digest(root / policy.OUTPUT):
        raise ValueError('Prepared solid changed before independent inspection')
    if record['effective_route'] == 'preserve' and record['result_sha256'] != record['source_sha256']:
        raise ValueError('Preservation must retain the exact source bytes')
    if record['effective_route'] in ('preserve', 'local'):
        if digest(root / 'models/A_solid_repaired_final.glb') != record['model_sha256']:
            raise ValueError('Solid export changed before independent inspection')
    if record['effective_route'] == 'local':
        expected_vertices, expected_faces, changes = apply_local(*load_mesh(root / policy.SOURCE), record['proposal'])
        actual_vertices, actual_faces = load_mesh(root / policy.OUTPUT)
        if not (np.array_equal(actual_vertices, expected_vertices) and np.array_equal(actual_faces, expected_faces)):
            raise ValueError('Solid output is not the authorized bounded local edit')
    delegate(settings)
    receipt_path = root / 'inspection/receipt.json'
    receipt = read(receipt_path)
    receipt.setdefault('evidence', {})['solid_preparation'] = record
    admission = boolean_usable(*load_mesh(root / policy.OUTPUT))
    receipt['evidence']['solid_boolean_admission'] = admission
    receipt['checks']['boolean_usable'] = admission['boolean_usable']
    receipt['hard_pass'] = all(receipt['checks'].values())
    try:
        comparison = render_comparison(root, record)
        receipt['evidence']['solid_comparison'] = comparison
        receipt['media'].extend(str(root / name) for name in comparison['images'])
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        receipt['evidence']['solid_comparison_error'] = dict(category='evidence_delivery', reason=str(error))
    save(receipt_path, receipt)


@contextmanager
def scope(spec):
    if not policy.enabled(spec):
        yield
        return
    import stage_worker
    original = stage_worker.main

    def main(settings):
        if settings.get('stage') != 'solid' or settings.get('operation') not in ('default', 'reinspect'):
            return original(settings)
        if settings.get('phase') == 'execute':
            return execute(settings, original)
        if settings.get('phase') == 'inspect':
            return inspect(settings, original)
        raise ValueError('Solid preparation requires separate managed execution and inspection')

    with patch.object(stage_worker, 'main', main):
        yield
