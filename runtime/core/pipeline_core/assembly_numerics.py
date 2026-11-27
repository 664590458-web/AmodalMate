import numpy as np


def unique_closed_endpoint(points, closure_tolerance=0.0):
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError('Finite ordered contour points are required')
    if not np.isfinite(closure_tolerance) or closure_tolerance < 0:
        raise ValueError('Closure tolerance must be finite and nonnegative')
    if np.linalg.norm(values[0] - values[-1]) <= closure_tolerance:
        values = values[:-1]
    if len(values) < 3:
        raise ValueError('At least three contour samples are required')
    return values.copy()


def circle_fit_2d(points, closure_tolerance=0.0):
    values = unique_closed_endpoint(points, closure_tolerance)
    if values.shape[1] != 2:
        raise ValueError('Circle fitting requires planar 2D coordinates')
    origin = values.mean(axis=0)
    centered = values - origin
    scale = np.linalg.norm(centered, axis=1).max()
    if scale <= 0:
        raise ValueError('Degenerate circle samples')
    normalized = centered / scale
    matrix = np.column_stack((2 * normalized, np.ones(len(values))))
    solution, residuals, rank, singular = np.linalg.lstsq(matrix, (normalized * normalized).sum(axis=1), rcond=None)
    if rank < 3:
        raise ValueError('Collinear circle samples')
    center = origin + scale * solution[:2]
    radius_squared = solution[2] + solution[:2] @ solution[:2]
    if radius_squared <= 0 or not np.isfinite(radius_squared):
        raise ValueError('Invalid fitted circle radius')
    return center, float(scale * np.sqrt(radius_squared))


def angle_degrees(first, second, unoriented=False):
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != (3,) or second.shape != (3,) or not np.isfinite([first, second]).all():
        raise ValueError('Finite 3D directions are required')
    first_scale, second_scale = np.max(np.abs(first)), np.max(np.abs(second))
    if first_scale == 0 or second_scale == 0:
        raise ValueError('A zero vector has no direction')
    first, second = first / first_scale, second / second_scale
    first, second = first / np.linalg.norm(first), second / np.linalg.norm(second)
    cosine = float(first @ second)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(first, second)),
                                      abs(cosine) if unoriented else cosine)))
