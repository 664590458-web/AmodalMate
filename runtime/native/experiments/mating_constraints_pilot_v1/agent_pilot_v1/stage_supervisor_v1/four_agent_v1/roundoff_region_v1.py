import copy

import numpy as np
import trimesh


def canonical_mesh(mesh, unit_mm, length_tolerance_mm, require_representation=False):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or not np.isfinite(unit_mm) or unit_mm <= 0
            or not np.isfinite(length_tolerance_mm) or length_tolerance_mm <= 0):
        raise ValueError('Finite mesh, positive units and existing length allowance required')
    native = vertices / unit_mm
    with np.errstate(over='ignore', invalid='ignore'):
        rounded = native.astype(np.float32).astype(np.float64)
    if not np.isfinite(rounded).all():
        raise ValueError('Float32 representation is not finite')
    residual = np.abs(rounded - native)
    bound = 8 * np.finfo(np.float64).eps * np.maximum(1., np.abs(native))
    if require_representation and np.any(residual > bound):
        raise ValueError('Candidate is not float32 geometry with bounded float64 unit-roundtrip noise')
    canonical = rounded * unit_mm
    displacement = float(np.linalg.norm(canonical - vertices, axis=1).max())
    if displacement > length_tolerance_mm:
        raise ValueError('Representation displacement exceeds existing length allowance')
    if len(np.unique(canonical, axis=0)) != len(np.unique(vertices, axis=0)):
        raise ValueError('Representation would merge distinct vertices')
    for start in range(0, len(faces), 65536):
        selected = faces[start:start + 65536]
        before = vertices[selected]
        after = canonical[selected]
        before_normals = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
        after_normals = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
        orientation = np.einsum('ij,ij->i', before_normals, after_normals)
        if not np.isfinite(orientation).all() or np.any(orientation <= 0):
            raise ValueError('Representation would collapse or reverse a triangle')
    return trimesh.Trimesh(canonical, faces.copy(), process=False), dict(
        max_displacement_mm=displacement, coordinate_residual_max=float(residual.max()),
        distinct_vertices_preserved=True, triangle_orientation_preserved=True)


def check_region(original, modified, proposal, model_hash, length_tolerance_mm,
                 native_scale_mm=1., checker=None):
    if checker is None:
        from regions import change_check
        checker = change_check
    raw = checker(original, modified, proposal, model_hash)
    result = copy.deepcopy(raw)
    proof = dict(applied=False, raw_region_check=copy.deepcopy(raw), representations=[],
        geometry_modified=False, region_volume_threshold_changed=False, collision_checks_changed=False)
    result['roundoff_review'] = proof
    if raw['passed']:
        result['decision_basis'] = 'raw_region_check'
        return result
    if (not np.isfinite(length_tolerance_mm) or length_tolerance_mm <= 0
            or not np.isfinite(native_scale_mm) or native_scale_mm <= 0):
        raise ValueError('Frozen positive scale and length allowance required')
    representations = [('float32_mm', 1.)]
    if native_scale_mm != 1.:
        representations.append(('float32_native', float(native_scale_mm)))
    for name, unit_mm in representations:
        attempt = dict(representation=name, unit_mm=unit_mm, applied=False)
        proof['representations'].append(attempt)
        try:
            candidate, candidate_proof = canonical_mesh(modified, unit_mm, length_tolerance_mm, True)
            baseline, baseline_proof = canonical_mesh(original, unit_mm, length_tolerance_mm)
            checked = checker(baseline, candidate, proposal, model_hash)
        except ValueError as error:
            attempt['reason'] = str(error)
            continue
        attempt.update(candidate=candidate_proof, baseline=baseline_proof,
            same_precision_region_check=checked, applied=checked['passed'] is True)
        if checked['passed'] is True:
            proof.update(applied=True, representation=name, existing_length_tolerance_mm=length_tolerance_mm,
                candidate_coordinate_bound='8 * float64 epsilon * max(1, absolute coordinate in export units)')
            result.update(passed=True, next_action='review_repair', decision_basis='verified_same_precision_region_check',
                effective_outside_approved_region_mm3=checked['outside_approved_region_mm3'])
            return result
    result['decision_basis'] = 'raw_region_failure_not_explained_by_supported_roundoff'
    return result
