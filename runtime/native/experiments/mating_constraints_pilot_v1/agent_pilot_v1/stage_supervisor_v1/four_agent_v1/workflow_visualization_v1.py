from pathlib import Path

from common import digest, load, save


MESHES = dict(trellis='G4/raw.npz', cleanup='official_geometry_standard/G4/raw.npz',
    solid='solid_repair_final/raw.npz', repair='stage_repair/repaired.npz')
VIEWS = dict(front=[0, 0, 0], back=[0, 180, 0], side=[0, 90, 0],
    opposite_side=[0, -90, 0], top=[90, 0, 0], bottom=[-90, 0, 0], oblique=[25, 35, 0])


def render(root, directory, parameters):
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from paths import LIBRARY

    root, directory = Path(root), Path(directory)
    stages, views = parameters['stages'], parameters['views']
    if (not 1 <= len(stages) <= 3 or not set(stages) <= set(MESHES)
            or not 1 <= len(views) <= 4 or not set(views) <= set(VIEWS)):
        raise ValueError('Choose one to three named A meshes and one to four fixed shared views')
    meshes, sources = {}, {}
    for stage in stages:
        path = root / 'outputs' / MESHES[stage]
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to((root / 'outputs').resolve())):
            raise ValueError('Current A mesh is unavailable: ' + stage)
        with np.load(path, allow_pickle=False) as data:
            vertices, faces = data['vertices'], data['faces']
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError('Invalid retained mesh arrays')
        meshes[stage] = (vertices, faces)
        sources[stage] = dict(relative_path='outputs/' + MESHES[stage], sha256=digest(path))
    minimum = np.min([vertices.min(0) for vertices, faces in meshes.values()], axis=0)
    maximum = np.max([vertices.max(0) for vertices, faces in meshes.values()], axis=0)
    center, span = (minimum + maximum) / 2, float(np.linalg.norm(maximum - minimum) * 1.15)
    if span <= 0:
        raise ValueError('Degenerate mesh bounds')
    resolution, label_height = 384, 24
    size = (resolution * len(views), (resolution + label_height) * len(stages))
    shaded, silhouette = Image.new('RGB', size, 'white'), Image.new('RGB', size, 'white')
    renderer = load('workflow_readonly_mesh_renderer', LIBRARY / 'geometry.py')
    cameras = {}
    for column, name in enumerate(views):
        camera = dict(frame=Rotation.from_euler('xyz', VIEWS[name], degrees=True).as_matrix().tolist(),
            center_mm=center.tolist(), span_mm=span, resolution=resolution)
        cameras[name] = camera
        for row, stage in enumerate(stages):
            vertices, faces = meshes[stage]
            image, face_ids, unused = renderer.render(vertices, faces, camera)
            binary = np.full_like(image, 255)
            binary[face_ids >= 0] = [70, 120, 180]
            position = (column * resolution, row * (resolution + label_height))
            for sheet, pixels in ((shaded, image), (silhouette, binary)):
                sheet.paste(Image.fromarray(pixels), (position[0], position[1] + label_height))
                ImageDraw.Draw(sheet).text((position[0] + 5, position[1] + 4), stage + ' / ' + name, fill='black')
    work = directory / 'work'
    work.mkdir(parents=True, exist_ok=False)
    shaded.save(work / 'shaded.png')
    silhouette.save(work / 'silhouette.png')
    program = directory / 'program.py'
    program.write_text(Path(__file__).read_text())
    result = dict(media=['/work/shaded.png', '/work/silhouette.png'], sources=sources, cameras=cameras,
        renderer_sha256=digest(LIBRARY / 'geometry.py'), geometry_changed=False, B_read=False, GT_used=False,
        view_note='A-native shared cameras and union bounds; silhouettes remove shading, not geometry. '
            'These are not registered to the MM image and do not measure hidden GT recovery.')
    save(work / 'diagnosis.json', result)
    save(directory / 'execution.json', dict(status='executed', execution_kind='trusted_read_only_visualization',
        code_sha256=digest(program), implementation_sha256=digest(__file__), geometry_acceptance=False))
    save(root / 'diagnosis.json', result)
