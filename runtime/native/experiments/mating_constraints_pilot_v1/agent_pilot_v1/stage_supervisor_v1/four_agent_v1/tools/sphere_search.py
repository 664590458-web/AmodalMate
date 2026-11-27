from contextlib import contextmanager

import numpy as np

from common import read, save
import mating


@contextmanager
def exact_input_cache():
    original_support, original_solid = mating.support, mating.solid
    proofs, solids = {}, {}
    counts = dict(support_computations=0, support_cache_hits=0, solid_computations=0, solid_cache_hits=0)

    def support(mesh, center, radius, opening_axis, tolerance_fraction=.22):
        key = (id(mesh), tuple(np.asarray(center, dtype=float)), float(radius),
            tuple(np.asarray(opening_axis, dtype=float)), float(tolerance_fraction))
        if key not in proofs:
            proofs[key] = (mesh, original_support(mesh, center, radius, opening_axis, tolerance_fraction))
            counts['support_computations'] += 1
        else:
            counts['support_cache_hits'] += 1
        return proofs[key][1]

    def solid(mesh):
        key = id(mesh)
        if key not in solids:
            solids[key] = (mesh, original_solid(mesh))
            counts['solid_computations'] += 1
        else:
            counts['solid_cache_hits'] += 1
        return solids[key][1]

    mating.support, mating.solid = support, solid
    try:
        yield counts
    finally:
        mating.support, mating.solid = original_support, original_solid


def assemble(root, proposals=None):
    rejected, eligible = [], proposals
    if proposals is not None:
        candidates = {row['id']: row for row in read(root / 'outputs/agent_frozen/candidates.json')['candidates']}
        mesh, feature = mating.load_B(root)
        eligible = []
        counts = {}
        for pose in proposals:
            identity = pose['candidate_id']
            if identity not in candidates:
                raise ValueError('Unknown frozen candidate')
            counts[identity] = counts.get(identity, 0) + 1
            if counts[identity] > 312:
                raise ValueError('Too many proposed poses per candidate')
            rotation, translation = mating.validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
            center = np.asarray(candidates[identity]['center_mm']) @ rotation.T + translation
            error = float(np.linalg.norm(center - feature['center_mm']))
            if error > .001:
                rejected.append(dict(pose, static_pass=False, center_error_mm=error,
                    rejection_reason='Frozen candidate center alignment exceeds the unchanged 0.001 mm threshold',
                    collision_evaluated=False, radial_evaluated=False))
            else:
                eligible.append(pose)
        if not eligible:
            result = dict(passed=False, candidates=[], all_records=rejected, feasible_poses=[],
                B_feature_from_complete_B=feature, B_modified=False, GT_used=False, path_checked=False,
                early_rejections=len(rejected), exact_collision_calls=0)
            save(root / 'outputs/stage_assembly/results.json', result)
            return result
    with exact_input_cache() as cache:
        result = mating.assemble(root, eligible)
    result['all_records'] += rejected
    result.update(exact_input_cache=cache, early_rejections=len(rejected),
        cache_policy='Exact numeric inputs and unchanged mesh object only; no rounding or relaxed tolerances. New GLB-reloaded meshes are checked separately.')
    save(root / 'outputs/stage_assembly/results.json', result)
    return result
