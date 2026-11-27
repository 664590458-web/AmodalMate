import base64
import io
from functools import lru_cache
from pathlib import Path

from common import PROJECT, digest, load, object_hash, read, save, verify


@lru_cache(maxsize=1)
def preview_renderer():
    from numba import njit
    renderer = load('body_partner_renderer', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    renderer.raster = njit(cache=False)(renderer.raster.py_func)
    return renderer


def partner_evidence(state):
    hashes = read(state.directory / 'inputs.json')['B']
    verify(state.directory / 'input_B', hashes)
    source = state.directory / 'input_B/B_full.ply'
    checksum = digest(source)
    destination = state.directory / 'body_partner_review'
    record_path = destination / 'evidence.json'
    if record_path.exists():
        record = read(record_path)
        expected = dict(record)
        token = expected.pop('token')
        if (record['B_sha256'] != checksum or object_hash(expected) != token
                or digest(destination / 'views.jpg') != record['views_sha256']):
            raise ValueError('Frozen partner evidence changed')
        return record
    import numpy as np
    import trimesh
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation

    mesh = trimesh.load(source, force='mesh', process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid B mesh; do not substitute a GT view')
    span = float(np.linalg.norm(mesh.extents) * 1.15)
    if span <= 0:
        raise ValueError('Degenerate B mesh')
    renderer = preview_renderer()
    sheet = Image.new('RGB', (1152, 816), 'white')
    draw = ImageDraw.Draw(sheet)
    center = mesh.bounds.mean(axis=0)
    for index, angles in enumerate(([0, 0, 0], [0, 180, 0], [0, 90, 0], [90, 0, 0], [-90, 0, 0], [25, 35, 0])):
        frame = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        camera = dict(frame=frame.tolist(), center_mm=center.tolist(), span_mm=span, resolution=384)
        rendered = renderer.render(mesh.vertices, mesh.faces, camera)[0]
        left, top = (index % 3) * 384, (index // 3) * 408
        sheet.paste(Image.fromarray(rendered), (left, top + 24))
        draw.text((left + 8, top + 6), 'B only; view ' + str(index + 1), fill='black')
    destination.mkdir(parents=True, exist_ok=True)
    sheet.save(destination / 'views.jpg', quality=90)
    record = dict(schema='global_partner_evidence_v1', B_sha256=checksum,
        views_sha256=digest(destination / 'views.jpg'), bounds_B_frame=mesh.bounds.tolist(),
        vertices=len(mesh.vertices), faces=len(mesh.faces), source='input_B/B_full.ply',
        coordinate_note='B own frame; no A registration or GT assembly pose', GT_used=False,
        semantic_features='Interpret actual views; bounds do not prove mating function or hidden A shape')
    record['token'] = object_hash(record)
    save(record_path, record)
    return record


def image_message(path):
    from PIL import Image
    picture = Image.open(Path(path)).convert('RGB')
    picture.thumbnail((1152, 816))
    buffer = io.BytesIO()
    picture.save(buffer, format='JPEG', quality=85)
    return dict(type='input_image', image_url='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode())
