"""Agent-proposed, A-only observation calibration with separate recomputation."""
import copy
import json
import math
from pathlib import Path
import re

import numpy as np

from common import PROJECT, digest, load, object_hash, read, save

OPERATION = 'calibration_proposal'
SCHEMA = 'a_only_calibration_v1'
RAW = 'outputs/official_geometry_standard/G4/raw.npz'
OBS = 'outputs/scale_then_axis_v1/observation'
REPORT = 'reports/scale_then_axis_v1/observation'
INPUTS = ('inputs/camera.json', 'inputs/A_visible_mask.png',
          'inputs/occluder_mask.png', 'inputs/A_visible_white.png')
REQUIRED = {'schema', 'source_mesh_sha256', 'source_observation_sha256',
            'scale_mm_per_model_unit', 'observation_rotation_local_to_camera',
            'observation_xy_mm', 'evidence_ids', 'landmarks'}
INSTRUCTIONS = '''Scale has an optional calibration_proposal operation. Submit
parameters:{proposal:<a_only_calibration_v1>} and a normal evidence-led rework plan.
Use the CURRENT source binding below. This is a parameter submission, not sandbox
code or a geometry edit. Re-derive parameters from current A and visible evidence.
Observation convention: center=(native_bbox_min+native_bbox_max)/2;
camera_points=(native_points-center) @ R.T * scale; then add observation_xy_mm
to camera X,Y. Pixel u=n/2+X*n/span, v=n/2-Y*n/span. R must be a proper rotation.
Only uniform scale reaches downstream assembly. Observation R/XY are NOT A/B poses.
Landmarks are agent-proposed correspondences: {name,group,native_point:[x,y,z],
observed_pixel:[u,v]}. Use separate groups for principal body and asymmetric
features; distinguish visible emergence from hidden geometric intersections.
Only visible unoccluded pixels are valid observations. Use [] if unsupported;
missing feature evidence is then explicitly unmeasured, never zero error.
The executor reprojects the full current mesh, recomputes silhouette and grouped
landmark errors, and produces new overlays. Inspect actual images and local
features: high silhouette IoU or a valid receipt alone does NOT accept correspondence.
Default scale fitting is still available. Do not supply thresholds, acceptance
flags, nonuniform scaling, B/GT information or arbitrary paths. Existing local
no-improvement and recovery limits apply. Reuse of old numbers is not new evidence.'''


def proposal_schema():
    from workflow_contracts_v1 import closed, field
    number = field('number')
    point = lambda n: field('array', minItems=n, maxItems=n, items=number)
    name = field('string', minLength=1, maxLength=64, pattern=r'[A-Za-z0-9_.-]+')
    checksum = field('string', pattern=r'[0-9a-f]{64}')
    return closed(dict(schema=field('string', enum=[SCHEMA]),
        source_mesh_sha256=checksum, source_observation_sha256=checksum,
        scale_mm_per_model_unit=field('number', exclusiveMinimum=0),
        observation_rotation_local_to_camera=field('array', minItems=3, maxItems=3, items=point(3)),
        observation_xy_mm=point(2),
        evidence_ids=field('array', minItems=1, maxItems=8, uniqueItems=True,
            items=field('string', minLength=1, maxLength=100)),
        landmarks=field('array', maxItems=32, items=closed(dict(name=name, group=name,
            native_point=point(3), observed_pixel=point(2))))))


def validate(proposal):
    from workflow_contracts_v1 import validate as check
    check(proposal, proposal_schema(), 'calibration_proposal')
    rotation = np.asarray(proposal['observation_rotation_local_to_camera'], dtype=float)
    if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(rotation) - 1.) > 1e-6):
        raise ValueError('Observation rotation must be orthonormal with determinant +1')
    names = [row['name'] for row in proposal['landmarks']]
    if len(names) != len(set(names)):
        raise ValueError('Landmark names must be distinct')
    return proposal


def action_schema(state, role, action, contract):
    if action == 'execute_stage' and role == 'trellis' and state.next_stage() == 'scale':
        contract = copy.deepcopy(contract)
        operations = contract['properties']['operation']['enum']
        if OPERATION not in operations:
            operations.append(OPERATION)
        contract['properties']['parameters']['description'] = (
            'Default scale takes {}. calibration_proposal requires exactly {proposal:<schema below>}; '
            'a normal rework plan cites the same diagnostic evidence. No code or reuse_diagnostics.')
        contract['properties']['parameters']['properties'] = {'proposal': proposal_schema()}
    return contract


def regular(root, relative):
    root = Path(root).resolve()
    path = root / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError('Calibration needs a regular current input: ' + relative)
    return path


def source_binding(root):
    hashes = {name: digest(regular(root, name)) for name in INPUTS}
    return dict(source_mesh_sha256=digest(regular(root, RAW)),
        source_observation_sha256=object_hash(hashes))


def state_root(state):
    source = state.latest('cleanup')
    if not source or source.get('status') != 'accepted':
        raise ValueError('Calibration requires the accepted current cleanup')
    return state.directory / 'attempts' / source['id'] / 'workspace/cases' / state.spec['case_id']


def validate_for_state(state, role, parameters, plan, code=None, method=None, reuse=None):
    if role != 'trellis' or state.next_stage() != 'scale':
        raise PermissionError('Only the current TRELLIS-owned scale stage accepts calibration')
    if code or method or reuse:
        raise ValueError('Calibration accepts structured parameters, not code or artifact replacement')
    proposal = validate(parameters['proposal'])
    binding = source_binding(state_root(state))
    if any(proposal[key] != value for key, value in binding.items()):
        raise ValueError('Calibration source mesh/observation binding is stale')
    from workflow_diagnostics_v1 import current_trial
    allowed = {row['id'] for row in state.data.get('diagnostics', [])
        if row.get('B_available') is False and current_trial(state, row, role)}
    if not set(proposal['evidence_ids']) <= allowed:
        raise ValueError('Calibration evidence must be current, own-role, completed A-only diagnostics')
    if not set(proposal['evidence_ids']) <= set((plan or {}).get('evidence_ids', [])):
        raise ValueError('The calibration plan must cite its diagnostic evidence')


def enrich(messages, state, role):
    if role not in ('trellis', 'global') or state.next_stage() != 'scale':
        return messages
    try:
        binding = source_binding(state_root(state))
    except (OSError, ValueError):
        return messages
    messages = copy.deepcopy(messages)
    messages[0]['content'] += '\n' + INSTRUCTIONS + '\nCurrent calibration binding: ' + json.dumps(binding)
    return messages


def project(points, center, proposal, span, resolution):
    rotation = np.asarray(proposal['observation_rotation_local_to_camera'], dtype=float)
    camera = (np.asarray(points, dtype=float) - center) @ rotation.T * proposal['scale_mm_per_model_unit']
    camera[:, :2] += proposal['observation_xy_mm']
    pixels = camera[:, :2].copy()
    pixels[:, 0] = resolution / 2 + pixels[:, 0] * resolution / span
    pixels[:, 1] = resolution / 2 - pixels[:, 1] * resolution / span
    if not np.isfinite(camera).all() or not np.isfinite(pixels).all() or np.max(np.abs(pixels), initial=0) > 1e7:
        raise ValueError('Calibration projection exceeds finite raster bounds')
    return camera, pixels


def evaluate(root, proposal, destination):
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_erosion, binary_dilation
    validate(proposal)
    root, destination = Path(root), Path(destination)
    binding = source_binding(root)
    if any(proposal[key] != value for key, value in binding.items()):
        raise ValueError('Calibration proposal does not match the frozen mesh/observations')
    cam = read(regular(root, INPUTS[0]))
    span, n = cam.get('span_mm'), cam.get('resolution')
    if (cam.get('projection') != 'orthographic' or type(span) not in (float, int)
            or not math.isfinite(span) or span <= 0 or type(n) is not int or not 1 <= n <= 8192):
        raise ValueError('Finite positive orthographic span and bounded image resolution required')
    visible = np.asarray(Image.open(regular(root, INPUTS[1])).convert('L')) > 0
    occluded = np.asarray(Image.open(regular(root, INPUTS[2])).convert('L')) > 0
    observed = Image.open(regular(root, INPUTS[3])).convert('RGB')
    if visible.shape != (n, n) or occluded.shape != (n, n) or observed.size != (n, n):
        raise ValueError('Observation image dimensions differ from camera resolution')
    arrays = np.load(regular(root, RAW), allow_pickle=False)
    vertices, faces = arrays['vertices'], arrays['faces']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Current mesh is not finite indexed triangles')
    center = (vertices.min(0) + vertices.max(0)) / 2
    camera, _ = project(vertices, center, proposal, span, n)
    geometry = load('scale_calibration_geometry_v1', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    image, ids, _ = geometry.render(camera, faces, dict(frame=np.eye(3).tolist(),
        center_mm=[0, 0, 0], span_mm=span, resolution=n))
    mask = ids >= 0
    valid = ~occluded
    intersection = int((mask & visible & valid).sum())
    union = int(((mask | visible) & valid).sum())
    best = dict(scale_mm_per_model_unit=proposal['scale_mm_per_model_unit'],
        observation_rotation_local_to_camera=proposal['observation_rotation_local_to_camera'],
        observation_xy_mm=proposal['observation_xy_mm'], dense_IoU_768=intersection / max(union, 1))
    rows, grouped = [], {}
    for item in proposal['landmarks']:
        u, v = item['observed_pixel']
        if not (0 <= u < n and 0 <= v < n) or occluded[int(v), int(u)]:
            raise ValueError('A landmark observation is outside the visible unoccluded image')
        _, projected = project([item['native_point']], center, proposal, span, n)
        residual = float(np.linalg.norm(projected[0] - item['observed_pixel']))
        rows.append(dict(name=item['name'], group=item['group'],
            observed_pixel=item['observed_pixel'], projected_pixel=projected[0].tolist(), residual_px=residual))
        grouped.setdefault(item['group'], []).append(residual)
    measures = dict(visible_IoU=best['dense_IoU_768'],
        visible_false_negative_pixels=int((visible & ~mask & valid).sum()),
        visible_false_positive_pixels=int((mask & ~visible & valid).sum()),
        landmarks=rows, landmark_groups={key:dict(count=len(values),
            rms_px=float(np.sqrt(np.mean(np.square(values)))), max_px=max(values)) for key, values in grouped.items()},
        landmark_status='measured_agent_correspondences' if rows else 'not_measured',
        correspondences_independently_proven=False, correspondence_acceptance='requires_agent_review')
    destination.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(destination / 'best_observation.png')
    edge = mask & ~binary_erosion(mask)
    target = visible & ~binary_erosion(visible)
    allowed = ~binary_dilation(occluded, iterations=3)
    overlay = np.full((n, n, 3), 255, np.uint8)
    overlay[visible] = [200, 205, 210]
    overlay[occluded] = [235, 175, 75]
    overlay[edge & allowed] = [230, 40, 40]
    overlay[target & allowed] = [20, 185, 65]
    Image.fromarray(overlay).save(destination / 'contour_overlay.png')
    drawing = ImageDraw.Draw(observed)
    for row in rows:
        p, q = row['observed_pixel'], row['projected_pixel']
        drawing.line([tuple(p), tuple(q)], fill=(220, 40, 40), width=2)
        for point, color in [(p, (20, 185, 65)), (q, (230, 40, 40))]:
            x, y = point
            drawing.ellipse((x-3, y-3, x+3, y+3), fill=color)
        drawing.text(tuple(p), row['name'], fill=(0, 0, 0))
    observed.save(destination / 'landmark_overlay.png')
    fit = dict(source_sha256=binding['source_mesh_sha256'],
        source_observation_sha256=binding['source_observation_sha256'],
        method='agent A-only calibration; full frozen mesh reprojected by executor',
        used_camera_fields=['projection', 'span_mm', 'resolution'],
        ignored_camera_fields=['frame', 'center_mm', 'depth_reference'],
        raw_center_for_observation_only=center.tolist(), best=best, candidates=[best],
        relative_scale_spread=None, uncertainty_note='One submitted hypothesis; uncertainty and uniqueness not established',
        original_image_pixels_per_mm=n/span, calibration=measures)
    transfer = dict(schema='scale_only_v1', scale_mm_per_model_unit=best['scale_mm_per_model_unit'],
        source_mesh_sha256=binding['source_mesh_sha256'], near_best_scale_range=None,
        relative_scale_spread=None, provenance='A-only agent calibration; observation pose discarded; uniform scaling only')
    return fit, transfer


def execute(root, proposal):
    root = Path(root)
    fit, transfer = evaluate(root, proposal, root / REPORT)
    save(root / OBS / 'fit.json', fit)
    save(root / OBS / 'scale_only.json', transfer)
    save(root / OBS / 'calibration_proposal.json', dict(schema=SCHEMA,
        proposal=proposal, proposal_sha256=object_hash(proposal)))
    save(root / 'worker_result.json', dict(completed=True,
        result=dict(operation=OPERATION, proposal_sha256=object_hash(proposal), automatic_acceptance=False)))


def inspect(root, expected_proposal, destination):
    root, destination = Path(root), Path(destination)
    record = read(regular(root, OBS + '/calibration_proposal.json'))
    proposal = record['proposal']
    if (record.get('proposal_sha256') != object_hash(proposal)
            or (expected_proposal is not None and proposal != expected_proposal)):
        raise ValueError('Saved proposal differs from the submitted worker job')
    fit, transfer = evaluate(root, proposal, destination / 'calibration')
    if read(root / OBS / 'fit.json') != fit or read(root / OBS / 'scale_only.json') != transfer:
        raise ValueError('Published calibration does not match independent recomputation')
    return dict(checks=dict(calibration_source_bound=True, calibration_recomputed=True,
            calibration_outputs_match=True), evidence=fit['calibration'],
        media=[str(destination / 'calibration/contour_overlay.png'),
               str(destination / 'calibration/landmark_overlay.png')])
