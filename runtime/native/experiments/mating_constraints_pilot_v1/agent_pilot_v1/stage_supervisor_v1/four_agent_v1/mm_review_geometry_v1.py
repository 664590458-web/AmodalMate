from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import mm_geometry_reasoning as geometry
import stability_mm_colors_v1 as colors


BASE_EVALUATE = colors.BASE_EVALUATE
BASE_INSPECT = geometry.inspect
QUALITY_CHECKS = ('material_iou', 'per_color_fit', 'known_material_interior_conflicts',
    'geometric_relations', 'visible_edge_support', 'each_primitive_observed')


def render(proposal, observed, visible):
    fields = {'schema', 'hypothesis', 'uncertainties', 'primitives', 'constraints', 'evidence_edges', 'evidence_curves'}
    if not isinstance(proposal, dict) or set(proposal) - fields or proposal.get('schema') != geometry.SCHEMA:
        raise ValueError('Use visible_geometry_v1 without custom acceptance fields')
    geometry._text(proposal.get('hypothesis'), 'visible hypothesis')
    uncertainty = proposal.get('uncertainties')
    if not isinstance(uncertainty, list) or not 1 <= len(uncertainty) <= 12:
        raise ValueError('Explicit hidden-shape uncertainty required')
    for text in uncertainty:
        geometry._text(text, 'uncertainty')
    primitives = proposal.get('primitives')
    if not isinstance(primitives, list) or not 1 <= len(primitives) <= 64:
        raise ValueError('Use 1..64 bounded geometric primitives')
    palette, _ = colors.observed_palette(proposal, observed, visible)
    palette = {tuple(color) for color in palette} | {(255, 255, 255)}
    image = np.full_like(observed, 255)
    identities, regions = {}, {}
    for primitive in primitives:
        if not isinstance(primitive, dict):
            raise ValueError('Each primitive must be an object')
        identity, color = primitive.get('id'), primitive.get('color')
        if not isinstance(identity, str) or not 1 <= len(identity) <= 80 or identity in identities:
            raise ValueError('Unique primitive id required')
        if (not isinstance(color, list) or len(color) != 3 or any(type(value) is not int for value in color)
                or tuple(color) not in palette):
            raise ValueError('Primitive color must be observed in visible A, or white background')
        if primitive.get('kind') == 'polygon':
            if set(primitive) != {'id', 'kind', 'vertices', 'color'}:
                raise ValueError('Unknown polygon fields')
            vertices = primitive.get('vertices')
            if not isinstance(vertices, list) or not 3 <= len(vertices) <= 128:
                raise ValueError('Polygon needs 3..128 vertices')
            vertices = geometry._points(vertices, (len(vertices), 2), identity)
            if np.max(np.abs(vertices)) > 2 * max(observed.shape[:2]):
                raise ValueError('Primitive exceeds bounded canvas')
            edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)
            area = abs(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], 1)
                - vertices[:, 1] * np.roll(vertices[:, 0], 1))) / 2
            if np.min(edges) <= 1e-6 or area <= 1e-6:
                raise ValueError('Zero-length edge or zero-area polygon: ' + identity)
            region = geometry.polygon_mask(observed.shape[:2], vertices)
        elif primitive.get('kind') == 'ellipse':
            if set(primitive) != {'id', 'kind', 'center', 'axes', 'color'}:
                raise ValueError('Unknown ellipse fields')
            center = geometry._points(primitive['center'], (2,), identity)
            axes = geometry._points(primitive['axes'], (2, 2), identity)
            if (np.max(np.abs(center)) > 2 * max(observed.shape[:2])
                    or np.max(np.abs(axes)) > 2 * max(observed.shape[:2])
                    or np.min(np.linalg.svd(axes, compute_uv=False)) <= 1e-6):
                raise ValueError('Singular or unbounded ellipse: ' + identity)
            region = geometry.ellipse_mask(observed.shape[:2], center, axes)
        else:
            raise ValueError('Unsupported primitive; use a polygon or ellipse')
        image[region] = color
        identities[identity], regions[identity] = primitive, region
    return image, identities, regions


def evaluate(proposal, values):
    prediction, candidate = BASE_EVALUATE(proposal, values)
    prediction.update(strict_applicable=prediction['applicable'], applicable=True,
        quality_warnings=[name for name in QUALITY_CHECKS if not prediction['checks'][name]],
        review_policy='mm_review_efficiency_v1', requires_body_review=True,
        automatic_acceptance=False, eligibility_meaning='Executable candidate for MM/global body review, not shape approval')
    return prediction, candidate


def inspect(root, source, code, execution_record=None):
    receipt = BASE_INSPECT(root, source, code)
    prediction = receipt['evidence'].get('independent_prediction', {})
    failure = None
    if execution_record:
        record = execution_record
        if record.get('returncode', 0) != 0:
            failure = dict(returncode=record.get('returncode'), stderr_tail=record.get('stderr', '')[-1800:],
                next_action='Use a self-contained /work/proposal.json writer or parameters.proposal_ref; old /input/outputs files are not mounted')
    receipt['evidence']['mm_review_efficiency'] = dict(
        category='execution_failure' if failure else 'reviewable_candidate' if receipt['hard_pass'] else 'invalid_proposal_or_integrity',
        execution_failure=failure, quality_warnings=prediction.get('quality_warnings', []),
        strict_applicable=prediction.get('strict_applicable', False),
        body_review_required=True, automatic_acceptance=False)
    return receipt


@contextmanager
def scope(execution_record=None):
    def inspect_bound(root, source, code):
        return inspect(root, source, code, execution_record)
    with patch.object(colors, 'BASE_RENDER', render), patch.object(colors, 'BASE_EVALUATE', evaluate), \
            patch.object(geometry, 'inspect', inspect_bound):
        yield
