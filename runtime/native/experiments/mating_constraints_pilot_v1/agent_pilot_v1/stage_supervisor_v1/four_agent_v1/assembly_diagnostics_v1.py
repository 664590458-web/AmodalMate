import numpy as np
import trimesh

from common import digest, read


CHECKS = ('mesh_health', 'export_precision', 'interfaces')


def bundle(root, checks, use_repaired=False):
    from adapters import load_A
    from autonomous import SurfaceQuery, current_feature
    if (not isinstance(checks, list) or not checks or len(set(checks)) != len(checks)
            or not set(checks).issubset(CHECKS)):
        raise ValueError('Choose distinct known diagnostic checks')
    moving, scale = load_A(root, repaired=use_repaired)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    source = 'outputs/stage_repair/repaired.npz' if use_repaired else 'outputs/solid_repair_final/raw.npz'
    result = dict(bundle='assembly_health_v1', A_source=source, A_sha256=digest(root / source),
        B_sha256=digest(root / 'inputs/B_full.ply'), scale_mm_per_native_unit=scale,
        geometry_changed=False, acceptance=False, GT_used=False,
        limitations='Measurements only. Bounds are not hole sizes; float32 risk is not a failed export certificate. No automatic repair or approval.')
    if 'mesh_health' in checks:
        result['mesh_health'] = {}
        for name, mesh in (('A', moving), ('B', fixed)):
            result['mesh_health'][name] = dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                finite=bool(np.isfinite(mesh.vertices).all()), watertight=bool(mesh.is_watertight),
                winding_consistent=bool(mesh.is_winding_consistent), is_volume=bool(mesh.is_volume),
                zero_area_faces=int((mesh.area_faces == 0).sum()), bounds_mm=mesh.bounds.tolist(),
                extents_mm=mesh.extents.tolist())
    if 'export_precision' in checks:
        rounded = trimesh.Trimesh(vertices=moving.vertices.astype(np.float32).astype(float),
            faces=moving.faces, process=False)
        degenerate = np.flatnonzero(rounded.area_faces == 0)
        result['export_precision'] = dict(native_zero_area_faces=int((moving.area_faces == 0).sum()),
            float32_zero_area_faces=len(degenerate), example_face_indices=degenerate[:8].tolist(),
            max_rounding_mm=float(np.abs(rounded.vertices-moving.vertices).max()),
            advisory_only=True, ordinary_roundoff_is_not_a_defect=True,
            final_transformed_export_still_requires_reloading=True)
    if 'interfaces' in checks:
        path = root / 'outputs/agent_frozen/candidates.json'
        result['interfaces'] = dict(available=path.is_file(), candidates=[])
        if path.is_file():
            frozen = read(path)
            if frozen.get('relation_schema') == 'agent_relation_v1':
                query = SurfaceQuery(moving)
                for candidate in frozen['candidates']:
                    moving_features = {}
                    for name, feature in candidate['A_features'].items():
                        current = current_feature(moving, feature, query)
                        moving_features[name] = dict(centroid_mm=current['centroid'].tolist(),
                            patch_span_mm=np.ptp(current['points'], axis=0).tolist(),
                            max_anchor_displacement_mm=current['maximum_anchor_displacement_mm'])
                    result['interfaces']['candidates'].append(dict(id=candidate['id'], A=moving_features,
                        B={name: dict(centroid_mm=feature['centroid_mm']) for name, feature in candidate['B_features'].items()},
                        constraints=candidate['constraints']))
            else:
                result['interfaces'].update(supported_schema=False,
                    reason='Use the existing type-specific diagnostics; no generic reinterpretation of this interface.')
    return result
