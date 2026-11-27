import numpy as np


def validate(vertices, faces, allow_degenerate=False):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid source mesh arrays')
    triangles = vertices[faces]
    if not allow_degenerate and np.any(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]), axis=1) == 0):
        raise ValueError('Zero-area triangles require an explicit upstream correction')


def boolean_usable(vertices, faces):
    import manifold3d
    import trimesh
    validate(vertices, faces, allow_degenerate=True)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    report = dict(watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
        is_volume=bool(mesh.is_volume), vertices=len(vertices), faces=len(faces), boolean_usable=False,
        zero_area_faces=int(np.count_nonzero(mesh.area_faces == 0)))
    if not report['is_volume'] or report['zero_area_faces']:
        return report
    solid = manifold3d.Manifold(manifold3d.Mesh64(np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.uint64)))
    report['manifold_status'] = str(solid.status())
    if solid.status() != manifold3d.Error.NoError or solid.is_empty():
        return report
    intersection = solid ^ solid
    report['boolean_usable'] = bool(intersection.status() == manifold3d.Error.NoError
        and not intersection.is_empty() and np.isfinite(intersection.volume()) and intersection.volume() > 0)
    return report


def apply_local(vertices, faces, proposal):
    validate(vertices, faces)
    region = np.asarray(proposal['region'], dtype=float)
    if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] > region[1]):
        raise ValueError('A finite ordered local region is required')
    inside = np.all((vertices >= region[0]) & (vertices <= region[1]), axis=1)
    selected = np.all(inside[faces], axis=1)
    removal = proposal.get('remove_duplicate_faces', [])
    if any(type(index) is not int or index < 0 or index >= len(faces) for index in removal):
        raise ValueError('Invalid duplicate face ID')
    if len(set(removal)) != len(removal):
        raise ValueError('Repeated duplicate face ID')
    kept = np.ones(len(faces), dtype=bool)
    kept[removal] = False
    signatures = {tuple(row) for row in np.sort(faces[kept], axis=1)}
    if any(not selected[index] or tuple(sorted(faces[index])) not in signatures for index in removal):
        raise ValueError('Only a selected duplicate with a retained original can be removed')
    mapping = np.arange(len(vertices))
    welds = proposal.get('welds', [])
    sources = [pair[0] for pair in welds]
    if len(set(sources)) != len(sources):
        raise ValueError('Repeated weld source')
    for source, target in welds:
        if (type(source) is not int or type(target) is not int or source == target
                or min(source, target) < 0 or max(source, target) >= len(vertices)
                or not inside[source] or not inside[target] or target in sources):
            raise ValueError('Invalid, chained or out-of-region weld')
        if np.any(np.any(faces == source, axis=1) & ~selected):
            raise ValueError('Welding would modify a face outside the approved local region')
        mapping[source] = target
    result_faces = mapping[faces[kept]].copy()
    additions = proposal.get('add_boundary_faces', [])
    if additions:
        import trimesh
        mesh = trimesh.Trimesh(vertices, result_faces, process=False)
        edges, counts = np.unique(np.sort(mesh.edges, axis=1), axis=0, return_counts=True)
        boundary = set(edges[counts == 1].reshape(-1).tolist())
        extra = np.asarray(additions)
        if (extra.ndim != 2 or extra.shape[1] != 3 or extra.dtype.kind not in 'iu'
                or extra.min() < 0 or extra.max() >= len(vertices)
                or not np.all(inside[extra]) or not set(extra.reshape(-1)).issubset(boundary)):
            raise ValueError('Stitching must use explicit existing boundary vertices within the local region')
        result_faces = np.concatenate((result_faces, extra), axis=0)
    validate(vertices, result_faces)
    if len(np.unique(np.sort(result_faces, axis=1), axis=0)) != len(result_faces):
        raise ValueError('Local proposal leaves duplicate faces')
    original_ids = np.flatnonzero(kept)
    outside_positions = np.flatnonzero(~selected[original_ids])
    if not np.array_equal(result_faces[outside_positions], faces[original_ids[outside_positions]]):
        raise ValueError('Outside-region face identity changed')
    changed_ids = original_ids[np.any(result_faces[:len(original_ids)] != faces[original_ids], axis=1)]
    if not (len(changed_ids) or removal or additions):
        raise ValueError('Local proposal made no actual change')
    report = dict(region=region.tolist(), vertices_unchanged=True, outside_faces_unchanged=True,
        source_face_ids=original_ids.tolist(), welded_face_ids=changed_ids.tolist(),
        removed_duplicate_faces=removal, added_faces=additions, welds=welds,
        no_automatic_hole_filling=True, visual_review_required=True)
    return vertices.copy(), result_faces, report
