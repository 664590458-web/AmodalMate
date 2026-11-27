"""Rendering helpers used only for the 15918 input preparation."""
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_fill_holes, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/native/experiments/interface_batch_v2/scripts'))
import geometry as GEOMETRY


def camera(geometry, parts, eye=(1.0, 0.85, 1.2), resolution=640):
    normal = geometry.unit(eye)
    right = geometry.unit(np.cross([0.0, 1.0, 0.0], normal))
    if np.linalg.norm(right) < 0.1:
        right = geometry.unit(np.cross([0.0, 0.0, 1.0], normal))
    frame = np.column_stack([right, np.cross(normal, right), normal])
    coordinates = np.vstack([mesh.vertices for mesh in parts]) @ frame
    return dict(
        frame=frame.tolist(),
        center_mm=(((coordinates.min(0) + coordinates.max(0)) / 2) @ frame.T).tolist(),
        span_mm=float(np.ptp(coordinates, axis=0)[:2].max() * 1.2),
        resolution=resolution,
    )


def irregular_mask(foreground, fraction=0.40):
    rows, columns = np.where(foreground)
    controls = np.asarray(
        [
            [0.64, -0.08],
            [0.98, -0.04],
            [1.12, 0.10],
            [1.02, 0.26],
            [1.15, 0.42],
            [1.03, 0.62],
            [0.85, 0.87],
            [0.62, 0.94],
            [0.42, 0.76],
            [0.51, 0.60],
            [0.30, 0.43],
            [0.44, 0.25],
            [0.40, 0.10],
            [0.64, -0.08],
        ]
    )
    curve = CubicSpline(np.arange(len(controls)), controls, bc_type="periodic")(
        np.linspace(0, len(controls) - 1, 500, endpoint=False)
    )
    best = None
    for shift in np.linspace(-0.65, 0.65, 401):
        coordinates = np.column_stack(
            [
                columns.min() + (curve[:, 0] + shift) * (np.ptp(columns) + 1),
                rows.min() + curve[:, 1] * (np.ptp(rows) + 1),
            ]
        )
        canvas = Image.new("L", (foreground.shape[1], foreground.shape[0]), 0)
        ImageDraw.Draw(canvas).polygon(
            [tuple(point) for point in coordinates], fill=255
        )
        mask = np.asarray(canvas) > 0
        actual = float((foreground & mask).sum() / foreground.sum())
        error = abs(actual - fraction)
        if best is None or error < best[0]:
            best = error, mask, actual
    error, mask, actual = best
    if (
        error > 0.015
        or label(mask)[1] != 1
        or not np.array_equal(mask, binary_fill_holes(mask))
    ):
        raise ValueError(
            "Irregular occluder must be connected, hole-free and near the target coverage"
        )
    return mask, actual


def precise_ply(vertices, faces, path):
    with path.open('w') as stream:
        stream.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty double x\nproperty double y\nproperty double z\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n' % (len(vertices), len(faces)))
        np.savetxt(stream, vertices, fmt='%.17g')
        np.savetxt(stream, np.column_stack([np.full(len(faces), 3), faces]), fmt='%d')
    restored = trimesh.load(path, force='mesh', process=False)
    assert np.array_equal(restored.vertices, vertices) and np.array_equal(restored.faces, faces)
