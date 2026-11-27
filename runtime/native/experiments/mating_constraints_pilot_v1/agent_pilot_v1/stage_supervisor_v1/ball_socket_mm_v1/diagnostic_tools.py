import math


def validate_reference(parameters):
    if set(parameters) - {'reference'}:
        raise ValueError('Known diagnostics accept only reference')
    if 'reference' not in parameters:
        return
    reference = parameters['reference']
    if not isinstance(reference, dict) or set(reference) != {'rays'}:
        raise ValueError('reference must contain rays only')
    rays = reference['rays']
    if not isinstance(rays, list) or not 1 <= len(rays) <= 128:
        raise ValueError('1..128 rays required')
    for ray in rays:
        if not isinstance(ray, dict) or set(ray) != {'origin_mm', 'axis'}:
            raise ValueError('Each ray requires origin_mm and axis')
        for values in ray.values():
            if not isinstance(values, list) or len(values) != 3 or any(type(value) not in (float, int) or not math.isfinite(value) for value in values):
                raise ValueError('Finite 3-vectors required')
        if sum(value * value for value in ray['axis']) < 1e-18:
            raise ValueError('Ray direction cannot be zero')


def zero_area_count(source):
    import numpy as np
    with np.load(source, allow_pickle=False) as arrays:
        vertices, faces = arrays['vertices'], arrays['faces']
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Invalid mesh; cannot rule out topology methods')
    triangles = vertices[faces]
    area_vectors = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return int((np.linalg.norm(area_vectors, axis=1) == 0).sum())
