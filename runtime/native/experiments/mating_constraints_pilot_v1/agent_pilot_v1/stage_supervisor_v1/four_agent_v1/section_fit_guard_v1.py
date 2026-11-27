import copy

import numpy as np

from common import object_hash, read, save
from collaboration import contract_hash


METHOD = 'monotone_section_map_v1'
FIELD = 'section_fit_contract'


def validate(contract):
    fields = {'method', 'origin_mm', 'basis_rows', 'source_bounds_mm', 'target_bounds_mm', 'evidence_ids'}
    if not isinstance(contract, dict) or set(contract) != fields or contract['method'] != METHOD:
        raise ValueError('A complete monotone_section_map_v1 contract is required')
    origin = np.asarray(contract['origin_mm'], dtype=float)
    basis = np.asarray(contract['basis_rows'], dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Finite section origin in A_native_mm required')
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), rtol=0., atol=1e-10)
            or abs(np.linalg.det(basis) - 1.) > 1e-10):
        raise ValueError('Right-handed orthonormal basis rows [transverse_u, transverse_v, axial] required')
    for key in ('source_bounds_mm', 'target_bounds_mm'):
        bounds = np.asarray(contract[key], dtype=float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError('Positive finite section bounds [[u_low,v_low],[u_high,v_high]] required')
    evidence = contract['evidence_ids']
    if (not isinstance(evidence, list) or not 1 <= len(evidence) <= 8
            or any(not isinstance(item, str) or not item for item in evidence)
            or len(set(evidence)) != len(evidence)):
        raise ValueError('Distinct current evidence references required')
    return copy.deepcopy(contract)


def approval_hash(region):
    return object_hash([contract_hash(region), validate(region.get(FIELD))])


def require_approval(region):
    if region.get('status') != 'approved' or region.get('approved_section_hash') != approval_hash(region):
        raise ValueError('Section mapping must match the globally approved combined plan and region')


def mapped_vertices(vertices_mm, contract):
    validate(contract)
    origin = np.asarray(contract['origin_mm'], dtype=float)
    basis = np.asarray(contract['basis_rows'], dtype=float)
    source = np.asarray(contract['source_bounds_mm'], dtype=float)
    target = np.asarray(contract['target_bounds_mm'], dtype=float)
    local = (np.asarray(vertices_mm, dtype=float) - origin) @ basis.T
    result = local.copy()
    for axis in (0, 1):
        values = local[:, axis]
        lower, upper = source[:, axis]
        target_lower, target_upper = target[:, axis]
        result[:, axis] = np.where(values <= lower, values + target_lower - lower,
            np.where(values >= upper, values + target_upper - upper,
                target_lower + (values - lower) * (target_upper - target_lower) / (upper - lower)))
    return result @ basis + origin


def inspect_arrays(before, before_faces, after, after_faces, contract):
    validate(contract)
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    before_faces, after_faces = np.asarray(before_faces), np.asarray(after_faces)
    shape_ok = (before.ndim == 2 and before.shape[1:] == (3,) and len(before) >= 4
        and before.shape == after.shape and np.isfinite(before).all() and np.isfinite(after).all())
    topology_ok = (before_faces.ndim == 2 and before_faces.shape[1:] == (3,)
        and len(before_faces) > 0 and np.issubdtype(before_faces.dtype, np.integer)
        and np.issubdtype(after_faces.dtype, np.integer) and np.array_equal(before_faces, after_faces))
    result = dict(checks=dict(finite_matching_vertices=bool(shape_ok), identical_connectivity=bool(topology_ok)),
        mapping_only_not_assembly_acceptance=True, wall_preservation='Corresponding coordinates outside each source band translate without transverse scaling; arbitrary Euclidean wall thickness is not certified.')
    if not shape_ok or not topology_ok or before_faces.min() < 0 or before_faces.max() >= len(before):
        result['checks']['valid_mesh_arrays'] = False
        result['passed'] = False
        return result
    basis = np.asarray(contract['basis_rows'], dtype=float)
    expected = mapped_vertices(before, contract)
    tolerance = max(1e-7, float(np.linalg.norm(np.ptp(before, axis=0))) * 1e-9)
    mapping_error = float(np.max(np.linalg.norm(after - expected, axis=1)))
    axial_error = float(np.max(np.abs((after - before) @ basis[2])))
    before_triangles, after_triangles = before[before_faces], after[after_faces]
    before_normal = np.cross(before_triangles[:, 1] - before_triangles[:, 0], before_triangles[:, 2] - before_triangles[:, 0])
    after_normal = np.cross(after_triangles[:, 1] - after_triangles[:, 0], after_triangles[:, 2] - after_triangles[:, 0])
    orientation = np.einsum('ij,ij->i', before_normal, after_normal)
    active = np.linalg.norm(before_normal, axis=1) > 0
    source, target = (np.asarray(contract[key], dtype=float) for key in ('source_bounds_mm', 'target_bounds_mm'))
    result['checks'].update(mapping_matches_approved=bool(mapping_error <= tolerance),
        axial_coordinates_preserved=bool(axial_error <= tolerance),
        no_new_collapsed_or_reversed_triangles=bool(np.all(orientation[active] > 0)))
    result.update(mapping_tolerance_mm=tolerance, mapping_error_mm=mapping_error, axial_error_mm=axial_error,
        maximum_displacement_mm=float(np.max(np.linalg.norm(after - before, axis=1))),
        transverse_factors=((target[1] - target[0]) / (source[1] - source[0])).tolist(),
        before_axial_length_mm=float(np.ptp(before @ basis[2])), after_axial_length_mm=float(np.ptp(after @ basis[2])),
        contract_hash=object_hash(contract), passed=all(result['checks'].values()))
    return result


def inspect_root(root, region):
    require_approval(region)
    scale = float(read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Frozen positive scale required')
    with np.load(root / 'outputs/solid_repair_final/raw.npz', allow_pickle=False) as before:
        with np.load(root / 'outputs/stage_repair/repaired.npz', allow_pickle=False) as after:
            result = inspect_arrays(before['vertices'] * scale, before['faces'],
                after['vertices'] * scale, after['faces'], region[FIELD])
    save(root / 'inspection/section_fit.json', result)
    return result
