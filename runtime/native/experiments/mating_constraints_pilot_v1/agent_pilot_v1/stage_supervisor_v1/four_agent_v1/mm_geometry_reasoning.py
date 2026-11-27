from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from common import HERE, copy_tree, digest, read, save
from mm_geometry_prior import INPUTS, load_inputs
from tools.geometry_primitives import dominant_colors, ellipse_mask, pixel_grid, polygon_mask, segment_distance


PRIOR = 'agent_geometry_v1'
SCHEMA = 'visible_geometry_v1'
RELATIONS = ('parallel', 'collinear', 'equal_length', 'reflection', 'concentric')


def capability_contract():
    return dict(operation='geometry_prior', parameters=dict(prior=PRIOR), code_required=True,
        decision_owner='MM: inspect, decide whether correction is needed, infer relations, choose tools or write a proposal script, review result; never forced by shape label',
        sequence='Review original MM first; if defective reject with evidence; retrieve own memory; propose script and causal plan; independent render/check; MM review; original global handoff',
        inputs='/input/inputs/{A_occluded.png,A_visible_white.png,A_visible_mask.png,occluder_mask.png,camera.json,mm_geometry_source.png}; source MM is a hypothesis, never observed evidence',
        python='NumPy, SciPy, PIL; sys.path.insert(0,"/input"); import geometry_tools. Helpers: pixel_grid, dominant_colors, boundary_contacts, fit_line, line_intersection, reflect, polygon_mask, ellipse_mask, segment_distance',
        output='/work/proposal.json only; no candidate image or custom validator is trusted',
        schema=dict(schema=SCHEMA, hypothesis='visible evidence supporting the selected geometric rules, not a provided shape label',
            uncertainties=['unobserved structure and alternative explanations'],
            primitives=[dict(id='unique_name', kind='polygon', vertices='3..32 ordered [x,y] image-pixel vertices', color='observed exact RGB triplet or [255,255,255] for a hole'),
                dict(id='another_name', kind='ellipse', center='[x,y]', axes='two independent 2D semiaxis vectors', color='RGB triplet')],
            constraints=[dict(kind='parallel or collinear or equal_length', first=['polygon_id', 'edge_index'], second=['polygon_id', 'edge_index']),
                dict(kind='reflection', first=['polygon_id', 'vertex_index'], second=['polygon_id', 'vertex_index'], axis='[[x,y],[x,y]]'),
                dict(kind='concentric', first='ellipse_id', second='ellipse_id')],
            evidence_edges=[dict(primitive='polygon_id', edge='integer edge index', reason='which original visible edge supports this rule')],
            evidence_curves=[dict(primitive='ellipse_id', reason='which original visible arc supports this hypothesis')]),
        constraints='At least one nontrivial relation tied to rendered primitives; at least two distinct visibly supported edges/arcs. Polygons draw in listed order. No supplied dimensions, thresholds or posthoc candidate selection.',
        fixed_checks='Independent rendering; observed-color and visible-material fit >=.95; >=20 observed pixels per material primitive; each evidence edge/arc >=20 boundary pixels within 2px and >=20px spatial span; relations <=2px residual; protected RGB exact',
        limits='2D orthographic, flat-color polygon/ellipse compositions only. Not arbitrary textured/photo/nonrigid shapes. Visible agreement and declared relations do not prove hidden shape. Abstain if support is inadequate; no B/GT/CAD/network/GPU.',
        memory='Script + conditions + failure/success evidence saved as an unverified case-specific MM method; read and adapt on new evidence, never replay old coordinates or auto-certify shape recovery',
        stop='Retain original and failure evidence. A reviewed failure may motivate a changed script with a causal plan; every revision restarts from original MM, never a corrected candidate. No identical-code retries or threshold relaxation. Report missing primitive/relation support.')


def _text(value, name):
    if not isinstance(value, str) or not 3 <= len(value) <= 3000:
        raise ValueError('Missing or oversized ' + name)


def _points(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError('Invalid finite coordinates: ' + name)
    return result


def render(proposal, observed, visible):
    if not isinstance(proposal, dict) or set(proposal) - {'schema', 'hypothesis', 'uncertainties', 'primitives', 'constraints', 'evidence_edges', 'evidence_curves'}:
        raise ValueError('Unknown proposal fields; acceptance thresholds are executor-owned')
    if proposal.get('schema') != SCHEMA:
        raise ValueError('Unsupported geometric proposal schema')
    _text(proposal.get('hypothesis'), 'visible hypothesis')
    uncertainty = proposal.get('uncertainties')
    if not isinstance(uncertainty, list) or not 1 <= len(uncertainty) <= 12:
        raise ValueError('Explicit hidden-shape uncertainty required')
    for item in uncertainty:
        _text(item, 'uncertainty')
    primitives = proposal.get('primitives')
    if not isinstance(primitives, list) or not 1 <= len(primitives) <= 16:
        raise ValueError('Provide 1..16 geometric primitives')
    colors, _ = dominant_colors(observed, visible)
    palette = {tuple(color) for color in colors} | {(255, 255, 255)}
    image = np.full_like(observed, 255)
    identities, regions = {}, {}
    for primitive in primitives:
        identity = primitive.get('id')
        if not isinstance(identity, str) or not 1 <= len(identity) <= 80 or identity in identities:
            raise ValueError('Unique primitive id required')
        color = primitive.get('color')
        if not isinstance(color, list) or len(color) != 3 or any(type(value) is not int for value in color) or tuple(color) not in palette:
            raise ValueError('Primitive color must come from visible A or white background')
        kind = primitive.get('kind')
        if kind == 'polygon':
            if set(primitive) != {'id', 'kind', 'vertices', 'color'}:
                raise ValueError('Unknown polygon fields')
            vertices = primitive.get('vertices')
            if not isinstance(vertices, list) or not 3 <= len(vertices) <= 32:
                raise ValueError('Polygon needs 3..32 vertices')
            vertices = _points(vertices, (len(vertices), 2), identity)
            if np.max(np.abs(vertices)) > 2 * max(observed.shape[:2]):
                raise ValueError('Primitive exceeds bounded canvas')
            if np.min(np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)) < 2:
                raise ValueError('Degenerate polygon edge')
            region = polygon_mask(observed.shape[:2], vertices)
        elif kind == 'ellipse':
            if set(primitive) != {'id', 'kind', 'center', 'axes', 'color'}:
                raise ValueError('Unknown ellipse fields')
            center = _points(primitive['center'], (2,), identity)
            axes = _points(primitive['axes'], (2, 2), identity)
            if np.max(np.abs(center)) > 2 * max(observed.shape[:2]) or np.max(np.abs(axes)) > 2 * max(observed.shape[:2]) or np.min(np.linalg.svd(axes, compute_uv=False)) < 2:
                raise ValueError('Degenerate or unbounded ellipse')
            region = ellipse_mask(observed.shape[:2], center, axes)
        else:
            raise ValueError('Unsupported primitive: report a capability gap')
        image[region] = color
        identities[identity], regions[identity] = primitive, region
    return image, identities, regions


def relation_checks(proposal, primitives):
    constraints = proposal.get('constraints')
    if not isinstance(constraints, list) or not 1 <= len(constraints) <= 64:
        raise ValueError('Declare 1..64 geometric relations')

    def vertices(reference):
        if not isinstance(reference, list) or len(reference) != 2:
            raise ValueError('Use primitive id and vertex/edge index')
        identity, index = reference
        primitive = primitives.get(identity, {})
        if primitive.get('kind') != 'polygon' or type(index) is not int or not 0 <= index < len(primitive['vertices']):
            raise ValueError('Invalid polygon reference')
        points = np.asarray(primitive['vertices'], dtype=float)
        return points[index], points[(index + 1) % len(points)]

    checks = []
    for relation in constraints:
        kind = relation.get('kind')
        fields = {'kind', 'first', 'second'} | ({'axis'} if kind == 'reflection' else set())
        if kind not in RELATIONS or set(relation) != fields or relation['first'] == relation['second']:
            raise ValueError('Invalid, trivial or unsupported relation')
        if kind == 'concentric':
            first, second = primitives.get(relation['first'], {}), primitives.get(relation['second'], {})
            if first.get('kind') != 'ellipse' or second.get('kind') != 'ellipse':
                raise ValueError('Concentric requires two ellipses')
            residual = np.linalg.norm(np.asarray(first['center']) - second['center'])
        else:
            first_start, first_end = vertices(relation['first'])
            second_start, second_end = vertices(relation['second'])
            first_delta, second_delta = first_end - first_start, second_end - second_start
            first_length, second_length = np.linalg.norm(first_delta), np.linalg.norm(second_delta)
            if kind == 'equal_length':
                residual = abs(first_length - second_length)
            elif kind in ('parallel', 'collinear'):
                residual = abs(float(np.linalg.det(np.stack([first_delta, second_delta])))) / min(first_length, second_length)
                if kind == 'collinear':
                    residual = max(residual, abs(float(np.linalg.det(np.stack([first_delta, second_start - first_start])))) / first_length)
            else:
                axis = _points(relation['axis'], (2, 2), 'reflection axis')
                direction = axis[1] - axis[0]
                if np.linalg.norm(direction) < 5:
                    raise ValueError('Reflection axis too short')
                direction /= np.linalg.norm(direction)
                delta = first_start - axis[0]
                reflected = axis[0] + 2 * (delta @ direction) * direction - delta
                residual = np.linalg.norm(reflected - second_start)
        checks.append(dict(relation=relation, residual_px=float(residual), passed=bool(residual <= 2)))
    return checks


def evaluate(proposal, values):
    observed, mask, visible, baseline = values
    rendered, primitives, regions = render(proposal, observed, visible)
    relations = relation_checks(proposal, primitives)
    known = ~mask
    colors, _ = dominant_colors(observed, visible)
    observed_boundary = np.zeros(mask.shape, dtype=bool)
    per_color = []
    for color in colors:
        actual = np.all(observed == color, axis=-1) & visible
        if actual.sum() < 20:
            continue
        predicted = np.all(rendered == color, axis=-1)
        union = ((actual | predicted) & known).sum()
        per_color.append(dict(color=color.tolist(), iou=float((actual & predicted & known).sum() / max(1, union))))
        observed_boundary |= actual & ~ndimage.binary_erosion(actual, structure=np.ones((3, 3)))
    observed_boundary &= ~ndimage.binary_dilation(mask, iterations=2)
    points = pixel_grid(mask.shape)[observed_boundary]
    edge_evidence = proposal.get('evidence_edges', [])
    curve_evidence = proposal.get('evidence_curves', [])
    if not isinstance(edge_evidence, list) or not isinstance(curve_evidence, list) or not 2 <= len(edge_evidence) + len(curve_evidence) <= 48:
        raise ValueError('At least two distinct visible edge/arc supports required')
    support, identities = [], set()
    for entry in edge_evidence + curve_evidence:
        _text(entry.get('reason'), 'edge/arc evidence')
        primitive = primitives.get(entry.get('primitive'), {})
        if entry in edge_evidence:
            if set(entry) != {'primitive', 'edge', 'reason'} or primitive.get('kind') != 'polygon':
                raise ValueError('Invalid evidence edge')
            index = entry.get('edge')
            if type(index) is not int or not 0 <= index < len(primitive['vertices']):
                raise ValueError('Invalid evidence edge index')
            vertices = np.asarray(primitive['vertices'])
            distances = segment_distance(points, vertices[index], vertices[(index + 1) % len(vertices)])
            identity = (primitive['id'], index)
        else:
            if set(entry) != {'primitive', 'reason'} or primitive.get('kind') != 'ellipse':
                raise ValueError('Invalid evidence curve')
            boundary = regions[primitive['id']] & ~ndimage.binary_erosion(regions[primitive['id']])
            distances = ndimage.distance_transform_edt(~boundary)[observed_boundary]
            identity = (primitive['id'], 'curve')
        if identity in identities:
            raise ValueError('Duplicate visible support is not new evidence')
        identities.add(identity)
        supported = points[distances <= 2]
        span = float(np.linalg.norm(np.ptp(supported, axis=0))) if len(supported) else 0.
        support.append(dict(reference=entry, pixels=len(supported), span_px=span, passed=len(supported) >= 20 and span >= 20))
    material = rendered.min(axis=2) < 245
    union = ((material | visible) & known).sum()
    material_iou = float((material & visible & known).sum() / max(1, union))
    band = ndimage.binary_dilation(observed_boundary | mask, iterations=2)
    conflict = int(((material != visible) & known & ~band).sum())
    primitive_support = []
    for identity, primitive in primitives.items():
        color = np.asarray(primitive['color'])
        support_pixels = int((regions[identity] & known & np.all(observed == color, axis=-1) & np.all(rendered == color, axis=-1)).sum())
        primitive_support.append(dict(id=identity, visible_pixels=support_pixels, passed=support_pixels >= 20))
    checks = dict(material_iou=material_iou >= .95, per_color_fit=bool(per_color) and all(row['iou'] >= .95 for row in per_color),
        known_material_interior_conflicts=conflict == 0, geometric_relations=all(row['passed'] for row in relations),
        visible_edge_support=all(row['passed'] for row in support), each_primitive_observed=all(row['passed'] for row in primitive_support))
    candidate = observed.copy()
    candidate[mask] = rendered[mask]
    return dict(applicable=all(checks.values()), checks=checks, material_iou=material_iou, per_color=per_color,
        known_interior_conflicts=conflict, relations=relations, visible_support=support, primitive_support=primitive_support,
        hypothesis=proposal['hypothesis'], uncertainties=proposal['uncertainties'], hidden_shape_proven=False), candidate


def proposal_file(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64000:
        raise ValueError('Expected a regular proposal.json of at most 64000 bytes')
    return read(path)


def execute(root, source, code, sandbox):
    from stage_worker import sandbox_run
    root, sandbox = Path(root), Path(sandbox)
    values, hashes = load_inputs(root)
    if not source or hashes['source_mm'] != source.get('image_sha256') or digest(root / 'outputs/mm/A_completed.png') != hashes['source_mm']:
        raise ValueError('Source provenance mismatch')
    destination = root / 'outputs/mm/geometry_prior'
    destination.mkdir(exist_ok=False)
    copy_tree(root / 'inputs/mm_geometry_source.png', destination / 'source.png')
    copy_tree(HERE / 'tools/geometry_primitives.py', destination / 'geometry_tools.py')
    (destination / 'program.py').write_text(code)
    isolated_inputs = root / 'geometry_reasoning_inputs'
    for name in INPUTS + ('mm_geometry_source.png',):
        copy_tree(root / 'inputs' / name, isolated_inputs / 'inputs' / name)
    copy_tree(destination / 'geometry_tools.py', isolated_inputs / 'geometry_tools.py')
    proposal, candidate = None, values[3]
    try:
        work = sandbox_run(isolated_inputs, sandbox, code)
        proposal = proposal_file(work / 'proposal.json')
        copy_tree(work / 'proposal.json', destination / 'proposal.json')
        prediction, candidate = evaluate(proposal, values)
    except (ValueError, TypeError, KeyError, OSError) as error:
        prediction = dict(applicable=False, reason=str(error)[:3000], hidden_shape_proven=False)
    passed = prediction['applicable']
    selected = candidate if passed else values[3]
    if proposal is not None:
        Image.fromarray(candidate).save(destination / 'proposed.png')
    if passed:
        Image.fromarray(selected).save(root / 'outputs/mm/A_completed.png')
        Image.fromarray(np.dstack([selected, (selected.min(2) < 245).astype(np.uint8) * 255])).save(root / 'outputs/mm/A_completed_rgba.png')
    save(destination / 'result.json', dict(schema=1, prior=PRIOR, source=source, input_hashes=hashes,
        proposal_sha256=digest(destination / 'proposal.json') if (destination / 'proposal.json').exists() else None,
        code_sha256=digest(destination / 'program.py'), toolkit_sha256=digest(destination / 'geometry_tools.py'),
        prediction=prediction, eligible=passed, selected='agent_proposal' if passed else 'source_unchanged',
        GT_used=False, B_used=False, generator_called=False, hidden_shape_proven=False, independent_inspection_required=True))
    save(root / 'worker_result.json', dict(completed=True, result=dict(geometry_prior=PRIOR, eligible=passed,
        generation=False, automatic_acceptance=False)))


def inspect(root, source, code):
    root = Path(root)
    destination = root / 'outputs/mm/geometry_prior'
    record = read(destination / 'result.json')
    values, hashes = load_inputs(root)
    observed, mask, visible, baseline = values
    prediction, candidate = dict(applicable=False), baseline
    try:
        prediction, candidate = evaluate(proposal_file(destination / 'proposal.json'), values)
    except (ValueError, TypeError, KeyError, OSError) as error:
        prediction['reason'] = str(error)[:3000]
    passed = prediction['applicable']
    completed = np.array(Image.open(root / 'outputs/mm/A_completed.png').convert('RGB'))
    rgba = np.array(Image.open(root / 'outputs/mm/A_completed_rgba.png').convert('RGBA'))
    expected = candidate if passed else baseline
    with Image.open(root / 'outputs/mm/output_native.png') as native:
        native_canvas = native.size == (1024, 1024)
    checks = dict(worker_completed=read(root / 'worker_result.json').get('completed') is True,
        source_and_inputs_verified=source == record.get('source') and hashes == record.get('input_hashes')
            and (source or {}).get('image_sha256') == hashes['source_mm'] and digest(destination / 'source.png') == hashes['source_mm'],
        registered_prior=record.get('prior') == PRIOR,
        agent_code_verified=isinstance(code, str) and (destination / 'program.py').read_text() == code
            and digest(destination / 'program.py') == record.get('code_sha256'),
        toolkit_verified=digest(destination / 'geometry_tools.py') == record.get('toolkit_sha256'),
        proposal_verified=(destination / 'proposal.json').is_file() and digest(destination / 'proposal.json') == record.get('proposal_sha256'),
        geometric_prior_applicable=passed,
        independent_prediction_matches=prediction == record.get('prediction'),
        independent_candidate_matches=np.array_equal(completed, expected),
        eligible_candidate=record.get('eligible') is True and record.get('selected') == 'agent_proposal',
        visible_RGB_unchanged=completed.shape == observed.shape and np.array_equal(completed[~mask], observed[~mask]),
        rgba_matches=rgba.shape == (*completed.shape[:2], 4) and np.array_equal(rgba[..., :3], completed)
            and np.array_equal(rgba[..., 3], (completed.min(2) < 245).astype(np.uint8) * 255),
        edit_mask_is_original_occlusion=np.array_equal(np.array(Image.open(root / 'outputs/mm/edit_mask.png').convert('L')) >= 128, mask),
        native_MM_provenance_canvas=native_canvas)
    output = root / 'inspection'
    output.mkdir(exist_ok=True)
    panels = [('Observed', observed), ('Original MM', baseline), ('MM geometric proposal' if passed else 'Rejected; original retained', completed)]
    canvas = Image.new('RGB', (1152, 426), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    for index, (label, pixels) in enumerate(panels):
        image = Image.fromarray(pixels)
        image.thumbnail((380, 380))
        canvas.paste(image, (index * 384 + (384 - image.width) // 2, 42 + (380 - image.height) // 2))
        draw.text((index * 384 + 8, 14), label, fill='black')
    canvas.save(output / 'geometry_prior_comparison.png')
    Image.fromarray(completed).save(output / 'MM.png')
    return dict(hard_pass=all(checks.values()), checks={key: bool(value) for key, value in checks.items()},
        evidence=dict(geometry_prior=PRIOR, source=source, independent_prediction=prediction,
            source_prompt_is_historical=True, hidden_shape_recovery_proven=False, B_used=False, GT_used=False),
        media=[str(output / 'geometry_prior_comparison.png'), str(output / 'MM.png')], automatic_acceptance=False, GT_used=False)
