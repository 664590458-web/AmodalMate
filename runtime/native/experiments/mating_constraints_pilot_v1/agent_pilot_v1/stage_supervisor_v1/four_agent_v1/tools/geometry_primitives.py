import numpy as np
from scipy import ndimage


def pixel_grid(shape):
    rows, columns = np.indices(shape)
    return np.stack([columns, rows], axis=-1).astype(float)


def dominant_colors(observed, visible, count=8):
    colors, counts = np.unique(observed[visible], axis=0, return_counts=True)
    order = np.argsort(-counts)[:count]
    return colors[order], counts[order]


def boundary_contacts(first, second, known):
    contact = first & ndimage.binary_dilation(second, structure=np.ones((3, 3))) & known
    rows, columns = np.where(contact)
    return np.column_stack([columns, rows]).astype(float)


def fit_line(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 5:
        raise ValueError('Line needs at least five observed 2D points')
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    return center, axes[0]


def line_intersection(first_origin, first_direction, second_origin, second_direction):
    matrix = np.column_stack([first_direction, -np.asarray(second_direction)])
    if abs(np.linalg.det(matrix)) < 1e-6:
        raise ValueError('Lines are parallel or ill-conditioned')
    distance = np.linalg.solve(matrix, np.asarray(second_origin) - first_origin)[0]
    return np.asarray(first_origin) + distance * np.asarray(first_direction)


def reflect(points, origin, direction):
    points, origin, direction = map(np.asarray, (points, origin, direction))
    direction = direction / np.linalg.norm(direction)
    relative = points - origin
    return origin + 2 * np.outer(relative @ direction, direction).reshape(relative.shape) - relative


def polygon_mask(shape, vertices):
    points = pixel_grid(shape)
    vertices = np.asarray(vertices, dtype=float)
    selected = np.zeros(shape, dtype=bool)
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        crossing = (start[1] > points[..., 1]) != (end[1] > points[..., 1])
        denominator = end[1] - start[1]
        if abs(denominator) > 1e-12:
            intercept = start[0] + (points[..., 1] - start[1]) * (end[0] - start[0]) / denominator
            selected ^= crossing & (points[..., 0] < intercept)
    return selected


def ellipse_mask(shape, center, axes):
    matrix = np.asarray(axes, dtype=float).T
    coordinates = (pixel_grid(shape) - center) @ np.linalg.inv(matrix).T
    return (coordinates ** 2).sum(axis=-1) <= 1


def segment_distance(points, start, end):
    points, start, end = map(np.asarray, (points, start, end))
    delta = end - start
    fraction = np.clip(((points - start) @ delta) / max(float(delta @ delta), 1e-12), 0, 1)
    return np.linalg.norm(points - start - fraction[..., None] * delta, axis=-1)
