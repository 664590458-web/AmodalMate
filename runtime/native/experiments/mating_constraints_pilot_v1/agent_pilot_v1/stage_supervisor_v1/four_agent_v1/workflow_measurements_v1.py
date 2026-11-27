import numpy as np


def _vector(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('Expected a finite three-dimensional vector')
    return vector


def _points(value):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected finite nonempty Nx3 points')
    return points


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
    first, second = _points(first_points), _points(second_points)
    if first.shape != second.shape:
        raise ValueError('Provide equally sized arrays with evidence-supported pairing')
    return np.linalg.norm(first - second, axis=1)


def plane_from_faces(vertices, faces, face_ids):
    vertices = _points(vertices)
    triangles = np.asarray(faces)
    identities = np.asarray(face_ids)
    if (triangles.ndim != 2 or triangles.shape[1:] != (3,) or triangles.dtype.kind not in 'iu'
            or identities.ndim != 1 or not len(identities) or identities.dtype.kind not in 'iu'
            or np.any(identities < 0) or np.any(identities >= len(triangles))):
        raise ValueError('Explicit valid triangle support indices are required')
    identities = np.unique(identities)
    selected = triangles[identities]
    if np.any(selected < 0) or np.any(selected >= len(vertices)):
        raise ValueError('Triangle vertex index is out of range')
    points = vertices[selected]
    crosses = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    weights = np.linalg.norm(crosses, axis=1)
    if np.any(weights == 0):
        raise ValueError('Degenerate triangles are not planar support')
    normal = _unit(crosses.sum(axis=0))
    center = np.average(points.mean(axis=1), weights=weights, axis=0)
    return dict(center=center, normal=normal, face_ids=identities.tolist(),
        maximum_plane_residual=float(np.max(np.abs((points - center) @ normal))),
        maximum_normal_deviation_degrees=max(vector_angle_degrees(value, normal) for value in crosses))


def planar_support(vertices, faces, seed_face, distance_tolerance, angle_tolerance_degrees):
    if (type(seed_face) is not int or not np.isfinite(distance_tolerance) or distance_tolerance < 0
            or not np.isfinite(angle_tolerance_degrees) or not 0 <= angle_tolerance_degrees < 90):
        raise ValueError('Declare a seed and finite feature-selection tolerances')
    seed = plane_from_faces(vertices, faces, [seed_face])
    triangles = np.asarray(faces)
    points = _points(vertices)[triangles]
    crosses = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    lengths = np.linalg.norm(crosses, axis=1)
    normals = crosses / np.maximum(lengths[:, None], np.finfo(float).tiny)
    deviations = np.degrees(np.arctan2(np.linalg.norm(np.cross(normals, seed['normal']), axis=1),
        np.clip(normals @ seed['normal'], -1., 1.)))
    residuals = np.max(np.abs((points - seed['center']) @ seed['normal']), axis=1)
    eligible = (lengths > 0) & (deviations <= angle_tolerance_degrees) & (residuals <= distance_tolerance)
    eligible[seed_face] = True
    by_vertex = {}
    for identity in np.flatnonzero(eligible):
        for vertex in triangles[identity]:
            by_vertex.setdefault(int(vertex), []).append(int(identity))
    selected, pending = {seed_face}, [seed_face]
    while pending:
        identity = pending.pop()
        neighbors = {other for vertex in triangles[identity] for other in by_vertex.get(int(vertex), ())}
        for other in sorted(neighbors - selected):
            if len(set(triangles[identity]) & set(triangles[other])) >= 2:
                selected.add(other)
                pending.append(other)
    return plane_from_faces(vertices, faces, sorted(selected))


def axis_relation(first_origin, first_direction, second_origin, second_direction):
    first, second = _unit(first_direction), _unit(second_direction)
    delta = _vector(second_origin) - _vector(first_origin)
    crossing = np.cross(first, second)
    length = np.linalg.norm(crossing)
    distance = abs(np.dot(delta, crossing / length)) if length > 1e-10 else np.linalg.norm(np.cross(delta, first))
    return dict(angle_degrees=vector_angle_degrees(first, second, unoriented=True),
        line_distance=float(distance), axial_offset=float(np.dot(delta, first)))


def paired_hole_offsets(first_centers, second_centers, normal):
    first, second = _points(first_centers), _points(second_centers)
    if first.shape != second.shape:
        raise ValueError('Explicit one-to-one hole correspondence is required')
    direction = _unit(normal)
    delta = second - first
    axial = delta @ direction
    return dict(radial=np.linalg.norm(delta - axial[:, None] * direction, axis=1),
        axial=axial, euclidean=paired_distances(first, second))


def section_clearance(first_wall, second_wall, inserted_section, direction):
    first, second, inserted = _points(first_wall), _points(second_wall), _points(inserted_section)
    axis = _unit(direction)
    reference = first[0]
    inner_first = float(np.max((first - reference) @ axis))
    inner_second = float(np.min((second - reference) @ axis))
    if inner_second <= inner_first:
        raise ValueError('Declared opposing walls do not bound an open interval in this direction')
    lower, upper = np.min((inserted - reference) @ axis), np.max((inserted - reference) @ axis)
    return dict(available_width=inner_second - inner_first, inserted_width=float(upper - lower),
        first_gap=float(lower - inner_first), second_gap=float(inner_second - upper))
