import numpy as np
from scipy import ndimage, optimize, signal


def grid(shape):
    rows, columns = np.indices(shape)
    return np.stack([columns, rows], axis=-1).astype(float)


def coordinates(points, parameters):
    theta, center_x, center_y, radius_x, radius_y, shear, ratio = parameters
    cosine, sine = np.cos(theta), np.sin(theta)
    delta = points - [center_x, center_y]
    normal = (-sine * delta[..., 0] + cosine * delta[..., 1]) / radius_y
    axial = (cosine * delta[..., 0] + sine * delta[..., 1] - shear * normal) / radius_x
    return axial, normal


def distance(points, parameters, length=None):
    axial, normal = coordinates(points, parameters)
    if length is None:
        excess = np.maximum(axial, 0)
    else:
        excess = np.maximum(np.maximum(axial, -length / parameters[3] - axial), 0)
    return np.hypot(excess, normal)


def boundary_residual(parameters, points):
    axial, normal = coordinates(points, parameters)
    positive = np.maximum(axial, 0)
    radius = np.maximum(np.hypot(positive, normal), 1e-8)
    gradient_axial = positive / (parameters[3] * radius)
    gradient_normal = (normal - positive * parameters[5] / parameters[3]) / (parameters[4] * radius)
    gradient = np.maximum(np.hypot(gradient_axial, gradient_normal), 1e-8)
    outer = (radius - 1) / gradient
    inner = (radius - parameters[6]) / gradient
    return np.where(np.abs(outer) < np.abs(inner), outer, inner)


def extract(observed, mask, visible, baseline):
    if observed.shape != baseline.shape or observed.shape[:2] != mask.shape or mask.shape != visible.shape:
        raise ValueError('Input shape mismatch')
    if not mask.any() or mask.all() or visible.sum() < 500:
        raise ValueError('Insufficient partial observation')
    if not np.array_equal(observed[~mask], baseline[~mask]):
        raise ValueError('MM changed protected pixels')
    colors, counts = np.unique(observed[visible & ~mask], axis=0, return_counts=True)
    if len(colors) < 2:
        raise ValueError('Visible top and side appearance are not separable')
    order = np.argsort(counts)[::-1]
    if counts[order[0]] / counts.sum() < .3:
        raise ValueError('No dominant planar color')
    top_color = colors[order[0]]
    dark_color = colors[order[1]]
    top = np.all(observed == top_color, axis=-1) & visible & ~mask
    boundary = top & ~ndimage.binary_erosion(top)
    boundary &= ~ndimage.binary_dilation(mask, iterations=3)
    points = grid(mask.shape)[boundary]
    if len(points) < 100:
        raise ValueError('Insufficient visible boundary')
    return top, points, top_color, dark_color


def fit_top(top, points, mask):
    best = None
    for theta in np.linspace(-np.pi / 2, np.pi / 2, 720, endpoint=False):
        normal = points @ [-np.sin(theta), np.cos(theta)]
        bins = np.arange(np.floor(normal.min()) - 1, np.ceil(normal.max()) + 2)
        histogram, edges = np.histogram(normal, bins=bins)
        peaks, _ = signal.find_peaks(histogram, distance=4)
        selected = peaks[np.argsort(histogram[peaks])[-4:]]
        score = histogram[selected].sum()
        if best is None or score > best[0]:
            best = (score, theta, np.sort(edges[selected] + .5))
    _, theta, offsets = best
    if len(offsets) != 4:
        raise ValueError('Four parallel edges not identified')
    axis = np.array([np.cos(theta), np.sin(theta)])
    if np.mean(points, axis=0) @ axis < np.mean(grid(mask.shape)[mask], axis=0) @ axis:
        theta += np.pi
        offsets = -offsets[::-1]
    axis = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-np.sin(theta), np.cos(theta)])
    half_width = (offsets[-1] - offsets[0]) / 2
    ratio = np.clip((offsets[2] - offsets[1]) / (2 * half_width), .08, .85)
    center_normal = (offsets[0] + offsets[-1]) / 2
    center = axis * (np.max(points @ axis) - half_width) + normal * center_normal
    lower = [theta - .08, center[0] - 110, center[1] - 110, 5, half_width * .7, -150, .05]
    upper = [theta + .08, center[0] + 110, center[1] + 110, 180, half_width * 1.3, 150, .9]
    fits = []
    for factor in [.6, 1., 1.5]:
        initial = [theta, *center, half_width * factor, half_width, 0., ratio]
        result = optimize.least_squares(boundary_residual, initial, args=(points,), bounds=(lower, upper), loss='soft_l1', f_scale=.7, max_nfev=400)
        fits.append(result)
    result = min(fits, key=lambda item: np.mean(np.minimum(boundary_residual(item.x, points) ** 2, 9)))
    residual = np.abs(boundary_residual(result.x, points))
    rho = distance(grid(mask.shape), result.x)
    prediction = (rho <= 1) & (rho >= result.x[6])
    axis = np.array([np.cos(result.x[0]), np.sin(result.x[0])])
    supported_extent = float(np.min(grid(mask.shape)[top] @ axis))
    known = ~mask & (grid(mask.shape) @ axis >= supported_extent)
    overlap = (prediction & top & known).sum() / max(1, ((prediction | top) & known).sum())
    metrics = {'median_px': float(np.median(residual)), 'p95_px': float(np.percentile(residual, 95)), 'visible_top_iou': float(overlap)}
    metrics['applicable'] = bool(metrics['median_px'] <= 1 and metrics['p95_px'] <= 2 and overlap >= .95)
    metrics['domain'] = 'Known pixels at or beyond the minimum axial coordinate of visible top material; full candidate checked separately'
    return result.x, metrics


def render_regions(points, parameters, length, shift):
    rho = distance(points, parameters, length)
    top = (rho <= 1) & (rho >= parameters[6])
    outer = rho <= 1
    hole = rho < parameters[6]
    for fraction in np.linspace(0, 1, 9)[1:]:
        shifted = distance(points - fraction * np.asarray(shift), parameters, length)
        outer |= shifted <= 1
        hole &= shifted < parameters[6]
    material = outer & ~hole
    return top, material, outer, hole


def fit_thickness(parameters, visible, mask):
    points = grid(mask.shape)[::4, ::4]
    axis = np.array([np.cos(parameters[0]), np.sin(parameters[0])])
    supported_extent = np.min(grid(mask.shape)[visible] @ axis)
    known = (~mask)[::4, ::4] & (points @ axis >= supported_extent)
    target = visible[::4, ::4]
    candidates = []
    for shift_x in range(-12, 13, 2):
        for shift_y in range(-12, 13, 2):
            _, material, _, _ = render_regions(points, parameters, 2000, [shift_x, shift_y])
            candidates.append((int(((material != target) & known).sum()), shift_x, shift_y))
    _, shift_x, shift_y = min(candidates)
    for delta_x in [-1, 0, 1]:
        for delta_y in [-1, 0, 1]:
            shift = [shift_x + delta_x, shift_y + delta_y]
            _, material, _, _ = render_regions(points, parameters, 2000, shift)
            candidates.append((int(((material != target) & known).sum()), *shift))
    return list(min(candidates)[1:])


def composite(observed, mask, generated):
    result = observed.copy()
    result[mask] = generated[mask]
    return result


def make_candidates(observed, mask, visible, baseline):
    top, points, top_color, dark_color = extract(observed, mask, visible, baseline)
    parameters, metrics = fit_top(top, points, mask)
    if not metrics['applicable']:
        return {'visible_fit': metrics, 'parameters': parameters.tolist(), 'status': 'prior_rejected'}, {}
    shift = fit_thickness(parameters, visible, mask)
    foreground = np.min(baseline, axis=-1) < 240
    labels, count = ndimage.label(foreground)
    if not count:
        raise ValueError('MM has no foreground')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    foreground = labels == np.argmax(sizes)
    axis = np.array([np.cos(parameters[0]), np.sin(parameters[0])])
    support = float(np.hypot(parameters[3], parameters[5]))
    minimum = np.min(grid(mask.shape)[foreground] @ axis)
    nominal_length = float(np.array(parameters[1:3]) @ axis - minimum - support)
    if nominal_length <= support:
        raise ValueError('Invalid MM hidden extent')
    report = {'status': 'candidates_generated', 'visible_fit': metrics, 'parameters': parameters.tolist(), 'thickness_shift_px': shift, 'top_color': top_color.tolist(), 'side_color': dark_color.tolist(), 'primary': 'nominal', 'length_source': 'MM outer silhouette; uncertain, not observed truth', 'candidates': {}}
    images = {}
    for name, multiplier in [('shorter', -.5), ('nominal', 0), ('longer', .5)]:
        length = nominal_length + multiplier * support
        predicted_top, material, _, _ = render_regions(grid(mask.shape), parameters, length, shift)
        rendered = np.full_like(observed, 255)
        rendered[material] = dark_color
        rendered[predicted_top] = top_color
        result = composite(observed, mask, rendered)
        conflict = (predicted_top != top) & ~mask
        top_boundary = top ^ ndimage.binary_erosion(top)
        boundary_band = ndimage.distance_transform_edt(~(top_boundary | mask)) <= 2
        severe = conflict & ~boundary_band
        material_boundary = visible ^ ndimage.binary_erosion(visible)
        material_band = ndimage.distance_transform_edt(~(material_boundary | mask)) <= 2
        severe_material = (material != visible) & ~mask & ~material_band
        completed_material = result.min(2) < 240
        _, material_components = ndimage.label(completed_material)
        _, slot_components = ndimage.label(ndimage.binary_fill_holes(completed_material) & ~completed_material)
        material_iou = float((material & visible & ~mask).sum() / max(1, ((material | visible) & ~mask).sum()))
        report['candidates'][name] = {'center_length_px': float(length), 'axial_support_radius_px': support,
            'known_top_conflict_beyond_2px': int(severe.sum()), 'known_material_conflict_beyond_2px': int(severe_material.sum()),
            'known_material_iou': material_iou, 'material_components': material_components, 'slot_components': slot_components,
            'recommended_for_inspection': bool(not severe.any() and not severe_material.any() and material_components == 1 and slot_components == 1),
            'outside_mask_exact': bool(np.array_equal(result[~mask], observed[~mask]))}
        images[name] = result
    return report, images
