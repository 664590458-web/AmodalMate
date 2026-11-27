import copy

import numpy as np
import trimesh

from precision_region_recovery_v1 import precision_check as baseline_precision_check


def canonical_pair(original, modified, length_tolerance_mm):
    original_vertices = np.asarray(original.vertices, dtype=np.float64)
    candidate_vertices = np.asarray(modified.vertices, dtype=np.float64)
    original_float32 = original_vertices.astype(np.float32).astype(np.float64)
    candidate_float32 = candidate_vertices.astype(np.float32).astype(np.float64)
    residual = np.abs(candidate_float32 - candidate_vertices)
    bound = 8 * np.finfo(np.float64).eps * np.maximum(1., np.abs(candidate_vertices))
    if not np.isfinite(original_float32).all() or not np.isfinite(candidate_float32).all():
        raise ValueError('Nonfinite numerical representation')
    if np.any(residual > bound):
        raise ValueError('Candidate is not float32 geometry with only double-precision roundtrip noise')
    displacement = float(np.linalg.norm(original_float32 - original_vertices, axis=1).max())
    if not np.isfinite(length_tolerance_mm) or length_tolerance_mm <= 0 or displacement > length_tolerance_mm:
        raise ValueError('Baseline float32 representation exceeds existing length allowance')
    proof = dict(candidate_roundtrip_max_mm=float(residual.max()),
        candidate_roundtrip_bound='8 * float64 epsilon * max(1, absolute coordinate)',
        baseline_rounding_max_mm=displacement, existing_length_tolerance_mm=length_tolerance_mm,
        all_candidate_coordinates_verified=True, actual_geometry_modified=False)
    return (trimesh.Trimesh(original_float32, original.faces, process=False),
        trimesh.Trimesh(candidate_float32, modified.faces, process=False), proof)


def precision_check(original, modified, proposal, model_hash, length_tolerance_mm):
    from regions import change_check
    result = baseline_precision_check(original, modified, proposal, model_hash, length_tolerance_mm)
    if result['passed']:
        return result
    result = copy.deepcopy(result)
    try:
        baseline, candidate, proof = canonical_pair(original, modified, length_tolerance_mm)
    except ValueError as error:
        result['roundtrip_reconciliation'] = dict(applied=False, reason=str(error))
        return result
    checked = change_check(baseline, candidate, proposal, model_hash)
    result['roundtrip_reconciliation'] = dict(proof, applied=checked['passed'], canonical_region_check=checked,
        region_volume_threshold_changed=False, collision_checks_changed=False)
    result['passed'] = checked['passed'] is True
    result['next_action'] = 'review_repair' if result['passed'] else result['next_action']
    if result['passed']:
        result['decision_basis'] = 'independent_float32_and_float64_roundtrip_region_check'
    return result
