import numpy as np


def _vector(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('Expected a finite three-dimensional vector')
    return vector


def _unit(value):
    vector = _vector(value)
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError('A direction cannot be zero')
    normalized = vector / scale
    return normalized / np.linalg.norm(normalized)


def vector_angle_degrees(first, second, unoriented=False):
    first_direction, second_direction = _unit(first), _unit(second)
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(first_direction, second_direction)),
        np.clip(np.dot(first_direction, second_direction), -1., 1.))))
    return min(angle, 180. - angle) if unoriented else angle


def plane_separation(first_point, second_point, normal):
    return float(abs(np.dot(_vector(second_point) - _vector(first_point), _unit(normal))))


def paired_distances(first_points, second_points):
    first, second = np.asarray(first_points, dtype=float), np.asarray(second_points, dtype=float)
    if (first.ndim != 2 or first.shape[1:] != (3,) or not len(first) or first.shape != second.shape
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError('Provide equally sized finite Nx3 arrays with evidence-supported pairing')
    return np.linalg.norm(first - second, axis=1)
