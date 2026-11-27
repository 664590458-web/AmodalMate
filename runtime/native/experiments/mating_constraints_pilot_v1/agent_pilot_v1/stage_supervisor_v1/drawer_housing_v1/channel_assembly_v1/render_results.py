import argparse
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from prepare import HERE, digest, read, save


def frame_from_eye(eye):
    normal = np.asarray(eye, dtype=float)
    normal /= np.linalg.norm(normal)
    horizontal = np.cross([0., 0., 1.], normal)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(normal, horizontal)
    return np.column_stack([horizontal, vertical, normal])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result', choices=['search_v1', 'selection_v2'], default='search_v1')
    directory = HERE / parser.parse_args().result
    selected = read(directory / 'selected_pose.json')
    candidate = read(HERE / 'A_candidate_frozen.json')
    audit = read(HERE / 'B_input_audit.json')
    cache = directory / 'renderer_cache'
    cache.mkdir(exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(cache)
    source = Path(__file__).resolve().parents[6] / 'experiments/interface_batch_v2/scripts/geometry.py'
    specification = importlib.util.spec_from_file_location('channel_assembly_view_renderer', source)
    renderer = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = renderer
    specification.loader.exec_module(renderer)
    housing = trimesh.load(candidate['source_A'], force='mesh', process=False)
    housing.apply_scale(1000.)
    mating = trimesh.load(audit['B_path'], force='mesh', process=False)
    rotation = np.asarray(selected['A_to_B_R'])
    translation = np.asarray(selected['A_to_B_t_mm'])
    mating.vertices = (mating.vertices - translation) @ rotation
    colors = {'A': (236, 142, 42), 'B': (43, 133, 213)}
    meshes = {'A': housing, 'B': mating}
    size = 640
    board = Image.new('RGB', (size * 2, (size + 48) * 2), 'white')
    draw = ImageDraw.Draw(board)
    views = [('Repaired A: four-wall through-channel', ['A'], [.35, -1., .48]),
        ('Complete B: unchanged geometry and dimensions', ['B'], [.35, -1., .65]),
        ('Static assembly: orange A + blue B', ['A', 'B'], [.35, -1., .48]),
        ('Same assembly: looking into opening', ['A', 'B'], [0., -1., .025])]
    for index, (label, members, eye) in enumerate(views):
        camera = dict(frame=frame_from_eye(eye).tolist(), center_mm=housing.bounds.mean(0).tolist(),
            span_mm=float(housing.extents.max() * 1.18), resolution=size)
        rgb = np.full((size, size, 3), 255, dtype=np.uint8)
        depth = np.full((size, size), -1e30)
        for member in members:
            mesh = meshes[member]
            image, identifiers, current_depth = renderer.render(mesh.vertices, mesh.faces, camera, color=colors[member])
            visible = (identifiers >= 0) & (current_depth > depth)
            rgb[visible] = image[visible]
            depth[visible] = current_depth[visible]
        picture = Image.fromarray(rgb)
        picture.save(directory / ('view_%d.jpg' % index), quality=95)
        origin = ((index % 2) * size, (index // 2) * (size + 48))
        draw.text((origin[0] + 12, origin[1] + 10), label, fill='black')
        board.paste(picture, (origin[0], origin[1] + 48))
    board.save(directory / 'key_assembly_views.jpg', quality=95)
    save(directory / 'render_provenance.json', dict(A_sha256=digest(candidate['source_A']), B_sha256=digest(audit['B_path']),
        pose_sha256=digest(directory / 'selected_pose.json'), actual_meshes=True, hidden_components=False,
        display_frame='A native coordinates; both parts and camera transformed together from exported B-fixed assembly',
        does_not_alter_assembly=True))


if __name__ == '__main__':
    main()
