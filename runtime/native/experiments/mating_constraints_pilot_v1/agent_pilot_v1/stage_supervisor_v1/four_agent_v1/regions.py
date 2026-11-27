import sys

from common import PROJECT, SUP, object_hash

sys.path.insert(0, str(PROJECT / 'vendor/python'))
sys.path.append(str(SUP / 'drawer_housing_v1'))
import manifold3d
import numpy as np
import trimesh
from inspection_cache_v1 import difference as cached_difference, difference_volume
from containment_geometry import mesh_from, solid


def region_solid(proposal):
    if proposal.get('coordinate_frame') != 'A_native_mm':
        raise ValueError('Regions must use scaled A native coordinates, in mm')
    primitives = proposal.get('volumes')
    if not isinstance(primitives, list) or not 1 <= len(primitives) <= 16:
        raise ValueError('One to sixteen explicit region volumes required')
    combined = None
    for primitive in primitives:
        kind = primitive.get('type')
        if kind == 'box':
            bounds = np.asarray(primitive['bounds_mm'], dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
                raise ValueError('Invalid 3D box bounds')
            part = solid(trimesh.creation.box(bounds=bounds))
        elif kind == 'sphere':
            center = np.asarray(primitive['center_mm'], dtype=float)
            radius = float(primitive['radius_mm'])
            if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
                raise ValueError('Invalid region sphere')
            part = manifold3d.Manifold.sphere(radius, 128).translate(center)
        else:
            raise ValueError('Region volumes support box and sphere; compose them for irregular areas')
        combined = part if combined is None else combined + part
    return combined


def validate_proposal(proposal, model_hash, evidence_ids):
    if proposal.get('model_hash') != model_hash:
        raise ValueError('Region is bound to an obsolete mesh or scale')
    if not isinstance(proposal.get('reason'), str) or len(proposal['reason']) < 12:
        raise ValueError('Explain structural evidence and intended changes')
    cited = proposal.get('evidence_ids', [])
    if not cited or not set(cited).issubset(evidence_ids):
        raise ValueError('Region needs current A-derived diagnostic/candidate evidence')
    geometry = region_solid(proposal)
    return dict(proposal, region_id=object_hash(proposal)[:20], region_volume_mm3=float(geometry.volume()),
        status='awaiting_global_review', protection_source='agent_defined_3D_not_image_mask')


def change_check(original, modified, proposal, model_hash):
    if proposal.get('status') != 'approved' or proposal.get('model_hash') != model_hash:
        raise ValueError('Current global-approved region required')
    if original.vertices.shape == modified.vertices.shape and np.array_equal(original.faces, modified.faces):
        before = original.vertices - original.vertices.mean(0)
        after = modified.vertices - modified.vertices.mean(0)
        scale = float(np.sum(before * after) / np.sum(before * before))
        residual = float(np.max(np.linalg.norm(after - before * scale, axis=1)))
        if residual < 1e-8 * max(1., float(original.extents.max())) and abs(scale - 1.) > 1e-7:
            raise ValueError('Uniform A rescaling is forbidden; return to A-only scale estimation')
    baseline, candidate = solid(original), solid(modified)
    ratios = np.asarray(modified.extents) / np.maximum(np.asarray(original.extents), 1e-15)
    factor = float(np.mean(ratios))
    if abs(factor - 1.) > 1e-7 and np.ptp(ratios) < 1e-7 * max(1., factor):
        normalized = modified.copy()
        normalized.vertices = (modified.vertices - modified.bounds.mean(0)) / factor + original.bounds.mean(0)
        normalized_solid = solid(normalized)
        difference = (baseline - normalized_solid) + (normalized_solid - baseline)
        if abs(float(difference.volume())) <= 1e-8 * max(1., abs(float(original.volume))):
            raise ValueError('Uniform A rescaling is forbidden even with remeshed or reordered topology')
    removed, added = cached_difference(baseline, candidate), cached_difference(candidate, baseline)
    changed = removed + added
    outside = changed - region_solid(proposal)
    removed_volume = difference_volume(baseline, candidate, removed)
    added_volume = difference_volume(candidate, baseline, added)
    outside_volume = abs(float(outside.volume()))
    return dict(passed=outside_volume <= 1e-6, next_action='review_repair' if outside_volume <= 1e-6 else 'revise_region_or_operation',
        removed_material_mm3=removed_volume, added_material_mm3=added_volume,
        changed_material_mm3=removed_volume + added_volume,
        changed_fraction=(removed_volume + added_volume) / float(original.volume),
        outside_approved_region_mm3=outside_volume, region_id=proposal['region_id'],
        fixed_2D_protection='disabled_not_passed', legacy_5_percent_enforced=False,
        legacy_5_percent_would_pass=(removed_volume + added_volume) <= .05 * float(original.volume))


def render_region(mesh, proposal, destination):
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from common import load

    renderer = load('four_region_renderer', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    region = region_solid(proposal)
    affected = mesh_from(solid(mesh) ^ region)
    region_mesh = mesh_from(region)
    center = mesh.bounds.mean(0)
    span = float(np.linalg.norm(mesh.extents) * 1.1)
    board = Image.new('RGB', (1152, 420), 'white')
    for index, angles in enumerate(([0, 0, 0], [0, 90, 0], [25, 35, 0])):
        camera = dict(frame=Rotation.from_euler('xyz', angles, degrees=True).as_matrix().tolist(),
            center_mm=center.tolist(), span_mm=span, resolution=384)
        image, _, depth = renderer.render(mesh.vertices, mesh.faces, camera, color=(125, 145, 165))
        if len(affected.faces):
            overlay, mask, surface_depth = renderer.render(affected.vertices, affected.faces, camera, color=(245, 135, 40))
            visible = (surface_depth >= depth - 1e-6) & (surface_depth > -1e20)
            image[visible] = overlay[visible]
        volume_image, _, volume_depth = renderer.render(region_mesh.vertices, region_mesh.faces, camera, color=(230, 75, 65))
        footprint = volume_depth > -1e20
        image[footprint] = (.82 * image[footprint] + .18 * volume_image[footprint]).astype(np.uint8)
        board.paste(Image.fromarray(image), (index * 384, 25))
    ImageDraw.Draw(board).text((15, 5), 'Agent-defined 3D region: orange affected material; pale red edit volume (not a 2D mask)', fill='black')
    board.save(destination, quality=92)
