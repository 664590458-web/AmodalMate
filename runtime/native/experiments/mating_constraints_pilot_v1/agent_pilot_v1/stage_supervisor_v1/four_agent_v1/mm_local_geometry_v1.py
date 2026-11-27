import copy

import numpy as np
from scipy import ndimage

from mm_geometry_reasoning import _points, _text, relation_checks
from tools.geometry_primitives import ellipse_mask, pixel_grid, polygon_mask, segment_distance


SCHEMA = 'local_visible_geometry_v1'


def capability_contract():
    return dict(schema=SCHEMA, operation='geometry_prior', parameters={'prior': 'agent_geometry_v1'},
        output='/work/proposal.json; agent writes the script and chooses all geometric parameters',
        fields=dict(schema=SCHEMA, hypothesis='visible evidence and local defect',
            uncertainties=['hidden extent, possible alternative shapes'],
            edit_polygon='3..32 [x,y] vertices; edit intersection with original occlusion ONLY',
            primitives=[dict(id='face', kind='ellipse', center='[x,y]', axes='two semiaxis vectors',
                color='observed RGB used to paint', observed_colors='1..64 observed RGBs belonging to this SAME geometric part'),
                dict(id='other', kind='polygon', vertices='3..32 [x,y]', color='observed RGB',
                    observed_colors='RGBs of this part, not unrelated surfaces')],
            constraints='legacy geometric relations; required for polygon parts; an ellipse itself is an analytic curve prior',
            evidence_edges='[{primitive,edge,reason}]', evidence_curves='[{primitive,reason}]'),
        compositing='Primitives layer in listed order; later observed parts/holes cover earlier ones. Start from ORIGINAL MM. '
            'Paint only primitive footprints intersecting edit_polygon and occlusion. '
            'Unpainted pixels keep original MM; original visible RGB is locked. White erasure needs an explicitly supported white primitive.',
        validation='Independently rasterize the proposed layered parts before any observation/baseline compositing. '
            'Check each exposed part; its edge/arc must match its OWN raw geometry. Executor selects its full bounding box plus 4px, '
            'never a caller-selected evidence window. Visible grouped-material IoU >=.95; no interior color/material conflict; '
            '>=20 visible pixels for paint color and each part; polygon >=2 supported edges plus relation; '
            'ellipse >=20 boundary pixels, >=20px span and >=12 of 48 angular bins. Occlusion edges are excluded.',
        limits='Flat-color orthographic polygon/ellipse overlays only, <=32 parts. Group colors only with visible semantic justification. '
            'A local numerical pass is NOT main-body acceptance or proof of hidden topology. MM and global still review the entire image. '
            'No B/GT files, supplied sample geometry, automatic circle choice, image-based truth or threshold overrides.')


def _polygon(value, shape, name):
    if not isinstance(value, list) or not 3 <= len(value) <= 32:
        raise ValueError('LOCAL_SCHEMA: ' + name + ' needs 3..32 vertices')
    vertices = _points(value, (len(value), 2), name)
    if np.max(np.abs(vertices)) > 2 * max(shape) or np.min(np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)) < 2:
        raise ValueError('LOCAL_SCHEMA: unbounded or degenerate ' + name)
    region = polygon_mask(shape, vertices)
    if region.sum() < 20:
        raise ValueError('LOCAL_SUPPORT: degenerate ' + name)
    return region


def _colors(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 64:
        raise ValueError('LOCAL_SCHEMA: supply 1..64 observed part colors')
    for color in value:
        if not isinstance(color, list) or len(color) != 3 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
            raise ValueError('LOCAL_SCHEMA: colors must be RGB integer triplets')
    if len({tuple(color) for color in value}) != len(value):
        raise ValueError('LOCAL_SCHEMA: duplicate part colors')
    return value


def evaluate(proposal, values):
    fields = {'schema', 'hypothesis', 'uncertainties', 'edit_polygon', 'primitives', 'constraints', 'evidence_edges', 'evidence_curves'}
    if not isinstance(proposal, dict) or set(proposal) != fields or proposal['schema'] != SCHEMA:
        raise ValueError('LOCAL_SCHEMA: use the documented local fields; thresholds are executor-owned')
    _text(proposal['hypothesis'], 'local hypothesis')
    if not isinstance(proposal['uncertainties'], list) or not 1 <= len(proposal['uncertainties']) <= 12:
        raise ValueError('LOCAL_SCHEMA: explicit uncertainty required')
    for uncertainty in proposal['uncertainties']:
        _text(uncertainty, 'uncertainty')
    observed, mask, visible, baseline = values
    if observed.shape != baseline.shape or mask.shape != observed.shape[:2] or visible.shape != mask.shape:
        raise ValueError('LOCAL_INPUT: inconsistent input shapes')
    known = ~mask
    editable = _polygon(proposal['edit_polygon'], mask.shape, 'edit_polygon') & mask
    if not editable.any():
        raise ValueError('LOCAL_EDIT: edit polygon does not intersect original occlusion')
    parts = proposal['primitives']
    if not isinstance(parts, list) or not 1 <= len(parts) <= 32:
        raise ValueError('LOCAL_CAPABILITY: provide 1..32 independently supported polygon/ellipse parts')
    identities, regions, reports = {}, {}, []
    grid = pixel_grid(mask.shape)
    candidate = baseline.copy()
    candidate[known] = observed[known]
    safe_known = known & ~ndimage.binary_dilation(mask, iterations=2)
    edges, curves = proposal['evidence_edges'], proposal['evidence_curves']
    if not isinstance(edges, list) or not isinstance(curves, list) or not 1 <= len(edges) + len(curves) <= 96:
        raise ValueError('LOCAL_SUPPORT: bounded edge/arc evidence required')
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError('LOCAL_SCHEMA: each primitive must be an object')
        identity, kind = part.get('id'), part.get('kind')
        if not isinstance(identity, str) or not 1 <= len(identity) <= 80 or identity in identities:
            raise ValueError('LOCAL_SCHEMA: unique primitive id required')
        expected = {'id', 'kind', 'color', 'observed_colors'} | ({'vertices'} if kind == 'polygon' else {'center', 'axes'})
        if set(part) != expected or kind not in ('polygon', 'ellipse'):
            raise ValueError('LOCAL_CAPABILITY: only documented polygon/ellipse fields supported')
        colors = _colors(part['observed_colors'])
        _colors([part['color']])
        if part['color'] not in colors:
            raise ValueError('LOCAL_COLOR: paint color must be in the observed part color group')
        if len({min(color) < 245 for color in colors}) != 1:
            raise ValueError('LOCAL_COLOR: never merge material and background/hole into one color group')
        if kind == 'polygon':
            region = _polygon(part['vertices'], mask.shape, identity)
        else:
            center = _points(part['center'], (2,), identity)
            axes = _points(part['axes'], (2, 2), identity)
            if max(np.max(np.abs(center)), np.max(np.abs(axes))) > 2 * max(mask.shape) or np.min(np.linalg.svd(axes, compute_uv=False)) < 2:
                raise ValueError('LOCAL_SCHEMA: unbounded or degenerate ellipse')
            region = ellipse_mask(mask.shape, center, axes)
        if region.sum() < 20:
            raise ValueError('LOCAL_SUPPORT: primitive outside canvas or too small')
        identities[identity], regions[identity] = part, region
    if not any((region & editable).any() for region in regions.values()):
        raise ValueError('LOCAL_EDIT: no primitive contributes to the local edit')
    for index, part in enumerate(parts):
        identity, kind = part['id'], part['kind']
        region = regions[identity]
        exposed = region.copy()
        for later in parts[index+1:]:
            exposed &= ~regions[later['id']]
        colors = part['observed_colors']
        rows, columns = np.where(region)
        domain = np.zeros(mask.shape, dtype=bool)
        domain[max(0, rows.min()-4):rows.max()+5, max(0, columns.min()-4):columns.max()+5] = True
        actual = np.zeros(mask.shape, dtype=bool)
        for color in colors:
            matches = np.all(observed == color, axis=2) & known
            if not (matches & domain).any():
                raise ValueError('LOCAL_COLOR: unobserved color in part ' + identity)
            actual |= matches
        actual &= known
        paint_pixels = int((np.all(observed == part['color'], axis=2) & known & exposed).sum())
        union = ((actual | exposed) & known & domain).sum()
        iou = float((actual & exposed & known).sum() / max(1, union))
        actual_boundary = actual & ~ndimage.binary_erosion(actual, structure=np.ones((3, 3)))
        predicted_boundary = region & ~ndimage.binary_erosion(region, structure=np.ones((3, 3)))
        exposed_boundary = exposed & ~ndimage.binary_erosion(exposed, structure=np.ones((3, 3)))
        interior = safe_known & domain & ~ndimage.binary_dilation(actual_boundary | exposed_boundary, iterations=2)
        conflicts = int(((actual != exposed) & interior).sum())
        boundary_points = grid[actual_boundary & safe_known & domain]
        support, seen = [], set()
        for entry in edges + curves:
            if not isinstance(entry, dict):
                raise ValueError('LOCAL_SCHEMA: evidence must be an object')
            if entry.get('primitive') != identity:
                continue
            _text(entry.get('reason'), 'support reason')
            angular_bins = None
            if entry in edges:
                index = entry.get('edge')
                if kind != 'polygon' or set(entry) != {'primitive', 'edge', 'reason'} or type(index) is not int or not 0 <= index < len(part['vertices']):
                    raise ValueError('LOCAL_SUPPORT: invalid edge reference')
                points = np.asarray(part['vertices'])
                distances = segment_distance(boundary_points, points[index], points[(index+1) % len(points)])
                key = index
            else:
                if kind != 'ellipse' or set(entry) != {'primitive', 'reason'}:
                    raise ValueError('LOCAL_SUPPORT: invalid curve reference')
                distances = ndimage.distance_transform_edt(~predicted_boundary)[actual_boundary & safe_known & domain]
                key = 'curve'
            if key in seen:
                raise ValueError('LOCAL_SUPPORT: duplicate evidence')
            seen.add(key)
            supported = boundary_points[distances <= 2]
            span = float(np.linalg.norm(np.ptp(supported, axis=0))) if len(supported) else 0.
            if kind == 'ellipse':
                normalized = (supported - np.asarray(part['center'])) @ np.linalg.inv(np.asarray(part['axes']).T).T
                angles = np.mod(np.arctan2(normalized[:, 1], normalized[:, 0]), 2*np.pi)
                angular_bins = len(np.unique(np.floor(angles * 48 / (2*np.pi)).astype(int)))
            passed = len(supported) >= 20 and span >= 20 and (angular_bins is None or angular_bins >= 12)
            support.append(dict(reference=copy.deepcopy(entry), pixels=len(supported), span_px=span, angular_bins=angular_bins, passed=passed))
        enough_support = len(support) >= (2 if kind == 'polygon' else 1) and all(row['passed'] for row in support)
        checks = dict(visible_part_iou=iou >= .95, no_interior_conflicts=conflicts == 0,
            observed_paint=paint_pixels >= 20, independent_boundary_support=enough_support)
        reports.append(dict(id=identity, iou=iou, interior_conflicts=conflicts, observed_paint_pixels=paint_pixels,
            checks=checks, support=support))
        candidate[region & editable] = part['color']
    if any(entry.get('primitive') not in identities for entry in edges + curves):
        raise ValueError('LOCAL_SUPPORT: evidence names an unknown primitive')
    constraints = proposal['constraints']
    if not isinstance(constraints, list):
        raise ValueError('LOCAL_SCHEMA: constraints must be a list')
    relations = relation_checks(proposal, identities) if constraints else []
    for identity, part in identities.items():
        if part['kind'] == 'polygon' and not any(
                isinstance(relation.get(side), list) and relation[side][0] == identity
                for relation in constraints for side in ('first', 'second')):
            raise ValueError('LOCAL_RELATION: each polygon needs a nontrivial declared relation')
    checks = dict(independent_parts=all(all(row['checks'].values()) for row in reports),
        relations=all(row['passed'] for row in relations),
        original_visible_RGB=np.array_equal(candidate[known], observed[known]),
        unrelated_masked_pixels=np.array_equal(candidate[mask & ~editable], baseline[mask & ~editable]))
    return dict(applicable=all(checks.values()), schema=SCHEMA, checks=checks, parts=reports, relations=relations,
        hypothesis=proposal['hypothesis'], uncertainties=proposal['uncertainties'], hidden_shape_proven=False,
        failure_code=None if all(checks.values()) else 'LOCAL_VISIBLE_FIT',
        next_action='MM inspect part checks, revise supported geometry or report a capability gap; whole-body review remains mandatory'), candidate
