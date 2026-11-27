from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import mm_geometry_reasoning as geometry


BASE_COLORS = geometry.dominant_colors
BASE_RENDER = geometry.render
BASE_EVALUATE = geometry.evaluate
BASE_CONTRACT = geometry.capability_contract


def observed_palette(proposal, observed, visible):
    colors, counts = BASE_COLORS(observed, visible)
    palette, support = colors.tolist(), counts.tolist()
    for primitive in proposal.get('primitives', []) if isinstance(proposal, dict) else []:
        color = primitive.get('color') if isinstance(primitive, dict) else None
        if (not isinstance(color, list) or len(color) != 3
                or any(type(value) is not int or not 0 <= value <= 255 for value in color)
                or color == [255, 255, 255] or color in palette):
            continue
        count = int((np.all(observed == color, axis=-1) & visible).sum())
        if count >= 20:
            palette.append(color)
            support.append(count)
    return np.asarray(palette, dtype=np.uint8).reshape(-1, 3), np.asarray(support)


def render(proposal, observed, visible):
    palette = observed_palette(proposal, observed, visible)
    with patch.object(geometry, 'dominant_colors', lambda *args, **kwargs: palette):
        return BASE_RENDER(proposal, observed, visible)


def evaluate(proposal, values):
    palette = observed_palette(proposal, values[0], values[2])
    with patch.object(geometry, 'dominant_colors', lambda *args, **kwargs: palette):
        return BASE_EVALUATE(proposal, values)


def capability_contract():
    contract = BASE_CONTRACT()
    contract['observed_palette'] = ('Top 8 observed colors plus explicitly proposed exact RGB colors with '
        'at least 20 original visible pixels; every additional color receives the original >=.95 color-fit check. '
        'White is background/hole only. Whole-mask replacement on white canvas remains unchanged. '
        'Polygon limit remains 3..32 vertices; split complex contours into supported primitives, '
        'never silently truncate vertices or lower visible-evidence checks.')
    return contract


@contextmanager
def scope():
    with patch.object(geometry, 'render', render), patch.object(geometry, 'evaluate', evaluate), \
            patch.object(geometry, 'capability_contract', capability_contract):
        yield
