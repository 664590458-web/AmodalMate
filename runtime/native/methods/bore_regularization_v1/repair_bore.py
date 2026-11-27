"""Conditional local bore regularization and precision-safe export, without localization."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'vendor/python'))
import manifold3d
import numpy as np
import trimesh


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def basis(axis):
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
        raise ValueError('Finite nonzero A-local axis required')
    axis = axis / np.linalg.norm(axis)
    horizontal = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
    horizontal /= np.linalg.norm(horizontal)
    return np.column_stack([horizontal, np.cross(axis, horizontal), axis])


def load_mesh(path, scale=1.):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive fixed source-to-mm scale required')
    with np.load(path, allow_pickle=False) as data:
        model = trimesh.Trimesh(np.array(data['vertices'], dtype=float) * scale, data['faces'], process=False)
    if not np.isfinite(model.vertices).all():
        raise ValueError('Nonfinite mesh vertices')
    return model


def solid(model):
    value = manifold3d.Manifold(manifold3d.Mesh64(np.array(model.vertices, dtype=np.float64, order='C', copy=True), np.array(model.faces, dtype=np.uint64, order='C', copy=True)))
    if value.status() != manifold3d.Error.NoError:
        raise ValueError(str(value.status()))
    return value


def from_solid(value):
    if value.status() != manifold3d.Error.NoError:
        raise ValueError(str(value.status()))
    data = value.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)


def topology(model):
    counts = np.bincount(model.edges_unique_inverse)
    return {'vertices': len(model.vertices), 'faces': len(model.faces), 'is_volume': bool(model.is_volume), 'boundary_edges': int((counts == 1).sum()), 'nonmanifold_edges': int((counts > 2).sum()), 'zero_area_faces': int((model.area_faces == 0).sum())}


def require_volume(model):
    result = topology(model)
    if not result['is_volume'] or result['boundary_edges'] or result['nonmanifold_edges'] or result['zero_area_faces']:
        raise ValueError(f'Valid closed solid required: {result}')
    return result


def validate_frame(origin, axis, segment):
    origin = np.asarray(origin, dtype=float)
    segment = np.asarray(segment, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Finite A-local origin required')
    if segment.shape != (2,) or not np.isfinite(segment).all() or segment[0] >= segment[1]:
        raise ValueError('Nonempty frozen finite segment required')
    return origin, basis(axis), segment


def cylinder(origin, axis, radius, segment):
    origin, frame, segment = validate_frame(origin, axis, segment)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Positive radius required')
    transform = np.eye(4)
    transform[:3, :3] = frame
    transform[:3, 3] = origin + frame[:, 2] * np.mean(segment)
    return trimesh.creation.cylinder(radius=radius, height=np.ptp(segment), sections=256, transform=transform)


def overlap(first, second):
    intersection = first ^ second
    if intersection.status() != manifold3d.Error.NoError:
        raise ValueError(str(intersection.status()))
    return max(0., float(intersection.volume()))


def ray_hits(vertices, faces, origin, direction):
    direction = np.asarray(direction, float)
    direction /= np.linalg.norm(direction)
    triangles = vertices[faces]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    crosses = np.cross(direction, second)
    determinant = (first * crosses).sum(1)
    selected = abs(determinant) > 1e-10
    delta = origin - triangles[selected, 0]
    crosses = crosses[selected]
    determinant = determinant[selected]
    bary_first = (delta * crosses).sum(1) / determinant
    products = np.cross(delta, first[selected])
    bary_second = products @ direction / determinant
    distance = (products * second[selected]).sum(1) / determinant
    valid = (bary_first >= -1e-7) & (bary_second >= -1e-7) & (bary_first + bary_second <= 1 + 1e-7)
    hits = np.sort(distance[valid])
    return hits[np.r_[True, np.diff(hits) > 1e-5]] if len(hits) else hits


def check_channel(model, origin, axis, radius, segment):
    origin, frame, segment = validate_frame(origin, axis, segment)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Positive channel radius required')
    angles = np.arange(32) * 2 * np.pi / 32
    radial = np.cos(angles)[:, None] * frame[:, 0] + np.sin(angles)[:, None] * frame[:, 1]
    offsets = np.vstack([np.zeros((1, 3)), .5 * radius * radial, .98 * radius * radial])
    projected = ((model.vertices - origin) @ frame[:, :2])[model.faces]
    lows, highs = projected.min(1), projected.max(1)
    blocked, remote, local_hits = [], [], []
    for offset in offsets:
        coordinate = offset @ frame[:, :2]
        selected = ((coordinate >= lows - 1e-7) & (coordinate <= highs + 1e-7)).all(1)
        hits = ray_hits(model.vertices, model.faces[selected], origin + offset, frame[:, 2])
        local = hits[(hits >= segment[0]) & (hits <= segment[1])]
        blocked.append(bool(len(local)))
        remote.append(len(hits) > len(local))
        local_hits.append(local.tolist())
    return {'total': len(offsets), 'clear': len(offsets) - sum(blocked), 'all_clear': not any(blocked), 'segment_mm': segment.tolist(), 'radius_mm': float(radius), 'rays_with_remote_intersections': sum(remote), 'local_hits_mm': local_hits, 'method': 'float64 finite closed-segment intersections; remote material retained'}


def clip_polygon(points, boundary, keep_above):
    output = []
    previous = points[-1]
    previous_inside = previous[2] >= boundary if keep_above else previous[2] <= boundary
    for current in points:
        current_inside = current[2] >= boundary if keep_above else current[2] <= boundary
        if current_inside != previous_inside:
            fraction = (boundary - previous[2]) / (current[2] - previous[2])
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous, previous_inside = current, current_inside
    return np.asarray(output)


def aperture_clearance(model, origin, axis, segment):
    origin, frame, segment = validate_frame(origin, axis, segment)
    center = origin + frame[:, 2] * np.mean(segment)
    occupancy = []
    for direction in [[1., .371, .217], [-.237, 1., .419], [.351, -.229, 1.]]:
        hits = ray_hits(model.vertices, model.faces, center, direction)
        if np.any(abs(hits) < 1e-7):
            return 0.
        occupancy.append(int((hits > 0).sum()) % 2 == 1)
    if len(set(occupancy)) != 1:
        raise ValueError('Ambiguous center occupancy; stop rather than infer an opening')
    if occupancy[0]:
        return 0.
    triangles = ((model.vertices - origin) @ frame)[model.faces]
    low, high = triangles[:, :, 2].min(1), triangles[:, :, 2].max(1)
    selected = (high >= segment[0]) & (low <= segment[1])
    whole = selected & (low >= segment[0]) & (high <= segment[1])
    pieces = [triangles[whole, :, :2]]
    partial = []
    for triangle in triangles[selected & ~whole]:
        polygon = clip_polygon(triangle, segment[0], True)
        if len(polygon) < 3:
            continue
        polygon = clip_polygon(polygon, segment[1], False)
        for index in range(1, len(polygon) - 1):
            partial.append(polygon[[0, index, index + 1], :2])
    if partial:
        pieces.append(np.asarray(partial))
    projected = np.concatenate(pieces)
    if not len(projected):
        raise ValueError('No surrounding material in frozen slab')
    edges = np.roll(projected, -1, axis=1) - projected
    crosses = edges[:, :, 0] * (-projected[:, :, 1]) - edges[:, :, 1] * (-projected[:, :, 0])
    inside = ((crosses >= -1e-12).all(1) | (crosses <= 1e-12).all(1)) & (abs(crosses.sum(1)) > 1e-12)
    if inside.any():
        return 0.
    fractions = np.clip(-(projected * edges).sum(2) / np.maximum((edges * edges).sum(2), 1e-30), 0., 1.)
    return float(np.linalg.norm(projected + fractions[:, :, None] * edges, axis=2).min())


def measure_wall(model, origin, axis, radius, segment):
    origin, frame, segment = validate_frame(origin, axis, segment)
    local = (model.vertices - origin) @ frame
    radial = np.linalg.norm(local[:, :2], axis=1)
    selected = (radial[model.faces].min(1) < 2 * radius) & (local[model.faces, 2].max(1) >= segment[0]) & (local[model.faces, 2].min(1) <= segment[1])
    faces = model.faces[selected]
    angles = (np.arange(128) + .271) * 2 * np.pi / 128
    directions = np.cos(angles)[:, None] * frame[:, 0] + np.sin(angles)[:, None] * frame[:, 1]
    distances = []
    for height in np.linspace(segment[0] + .2 * np.ptp(segment), segment[1] - .2 * np.ptp(segment), 3):
        for direction in directions:
            hits = ray_hits(model.vertices, faces, origin + frame[:, 2] * height, direction)
            positive = hits[(hits > 0) & (hits < 2 * radius)]
            distances.append(float(positive[0]) if len(positive) else np.nan)
    values = np.array(distances)
    good = values[np.isfinite(values)]
    return {'hits': len(good), 'total': len(values), 'wall_hit_fraction': float(np.isfinite(values).mean()), 'median_radius_mm': float(np.median(good)) if len(good) else None, 'min_radius_mm': float(good.min()) if len(good) else None, 'max_radius_mm': float(good.max()) if len(good) else None}


def quantize_bore_safely(vertices_mm, radius, segment):
    values = np.asarray(vertices_mm, dtype=np.float64)
    validate_frame([0., 0., 0.], [0., 0., 1.], segment)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Finite vertices and positive cutter radius required')
    quantized = (values * .001).astype(np.float32)
    if not np.isfinite(quantized).all():
        raise ValueError('Coordinates exceed float32 storage range')
    lower, upper = segment
    radial = np.linalg.norm(values[:, :2], axis=1)
    local = (radial <= radius + 1e-7) & (values[:, 2] >= lower - 1e-7) & (values[:, 2] <= upper + 1e-7)
    counters = {}
    for label, boundary, direction in [('lower', lower, -np.inf), ('upper', upper, np.inf)]:
        selected = local & (np.abs(values[:, 2] - boundary) < 1e-7)
        rounded = np.float32(boundary * .001)
        if (label == 'lower' and float(rounded) * 1000 > boundary) or (label == 'upper' and float(rounded) * 1000 < boundary):
            rounded = np.nextafter(rounded, np.float32(direction))
        quantized[selected, 2] = np.nextafter(rounded, np.float32(direction))
        counters[label + '_cap_vertices'] = int(selected.sum())
    angles = (np.arange(256) + .5) * 2 * np.pi / 256
    normals = np.column_stack([np.cos(angles), np.sin(angles)])
    apothem = radius * np.cos(np.pi / 256)
    candidates = np.flatnonzero(local & (radial > apothem - 1e-7))
    corrections, largest_steps = 0, 0
    for index in candidates:
        active = np.abs(normals @ values[index, :2] - apothem) < 1e-7
        if not active.any():
            continue
        for steps in range(9):
            if np.all(normals[active] @ (quantized[index, :2].astype(np.float64) * 1000) >= apothem + 1e-10):
                break
            if steps == 8:
                raise ValueError('Cavity requires more than eight float32 radial steps')
            quantized[index, :2] *= np.nextafter(np.float32(1.), np.float32(np.inf))
        corrections += steps > 0
        largest_steps = max(largest_steps, steps)
    displacement = np.linalg.norm(quantized.astype(np.float64) * 1000 - values, axis=1)
    counters.update(side_vertices_adjusted=int(corrections), largest_float32_radial_steps=int(largest_steps), maximum_vertex_quantization_displacement_mm=float(displacement.max()), maximum_local_interface_displacement_mm=float(displacement[local].max()) if local.any() else 0., selected_local_vertices=int(local.sum()))
    return quantized, counters


def export_safe(model, origin, axis, radius, edit_segment, wall_segment, output):
    require_volume(model)
    origin, frame, edit_segment = validate_frame(origin, axis, edit_segment)
    cutter = solid(cylinder(origin, axis, radius, edit_segment))
    before_volume = overlap(solid(model), cutter)
    if before_volume > 1e-6:
        raise ValueError(f'Actual material occupies cutter: {before_volume}mm3; export rounding is not a geometry repair')
    quantized, rounding = quantize_bore_safely((model.vertices - origin) @ frame, radius, edit_segment)
    exported = from_solid(solid(trimesh.Trimesh(quantized.astype(np.float64), model.faces, process=False)).simplify(1e-12))
    subset = set(map(tuple, exported.vertices)).issubset(set(map(tuple, quantized.astype(np.float64))))
    if not subset:
        raise ValueError('Simplification introduced new coordinates')
    transform = np.eye(4)
    transform[:3, :3] = frame
    transform[:3, 3] = origin * .001
    scene = trimesh.Scene()
    scene.add_geometry(exported, node_name='A_bore_local_frame', geom_name='A_regularized', transform=transform)
    path = Path(output) / 'A_candidate.glb'
    scene.export(path)
    loaded = trimesh.load(path, force='mesh', process=False)
    loaded.apply_scale(1000)
    result = {'source_full_tool_overlap_mm3': before_volume, 'rounding': rounding, 'subset_vertices_after_simplification': subset, 'topology': require_volume(loaded), 'full_tool_overlap_mm3': overlap(solid(loaded), cutter), 'expanded_channel': check_channel(loaded, origin, axis, radius, edit_segment), 'wall': measure_wall(loaded, origin, axis, radius, wall_segment), 'path': str(path), 'sha256': digest(path)}
    result['passed'] = result['full_tool_overlap_mm3'] <= 1e-6 and result['expanded_channel']['all_clear'] and result['wall']['hits'] == 384 and max(abs(result['wall'][key] - radius) for key in ['min_radius_mm', 'max_radius_mm']) < .002
    save(Path(output) / 'export_validation.json', result)
    if not result['passed']:
        raise ValueError('Export failed unchanged geometric gates; inspect export_validation.json')
    return result


def bounded_edit(model, support, origin, axis, radius, segment):
    require_volume(model)
    require_volume(support)
    origin, frame, segment = validate_frame(origin, axis, segment)
    outer = float(np.linalg.norm(((support.vertices - origin) @ frame)[:, :2], axis=1).max())
    if outer <= radius:
        raise ValueError('Support does not surround the intended bore')
    slab = solid(cylinder(origin, axis, 1.01 * outer, segment))
    before = solid(model)
    edited = (before + (solid(support) ^ slab)) - solid(cylinder(origin, axis, radius, segment))
    bounds = {}
    for name, difference in [('added', edited - before), ('removed', before - edited)]:
        outside = difference - slab
        if outside.status() != manifold3d.Error.NoError:
            raise ValueError(str(outside.status()))
        volume = max(0., float(outside.volume()))
        bounds[name] = {'volume_mm3': max(0., float(difference.volume())), 'outside_frozen_slab_mm3': volume}
        if volume > 1e-6:
            raise ValueError('Material change outside frozen slab')
    return from_solid(edited), bounds


def validated_reference(reference, input_path):
    if reference.get('input_sha256') != digest(input_path):
        raise ValueError('Input differs from frozen reference hash')
    if reference.get('localization_frozen') is not True or reference.get('location_source') != 'generated_A' or reference.get('B_used_for_location') is not False or reference.get('GT_used') is not False:
        raise ValueError('Explicit frozen A-only localization provenance required')
    origin, frame, edit_segment = validate_frame(reference['origin_mm'], reference['axis'], reference['edit_segment_mm'])
    _, _, wall_segment = validate_frame(origin, frame[:, 2], reference['wall_segment_mm'])
    if wall_segment[0] < edit_segment[0] or wall_segment[1] > edit_segment[1]:
        raise ValueError('Wall segment must lie inside the frozen edit segment')
    return origin, frame[:, 2], edit_segment, wall_segment


def run(args):
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT / 'experiments'):
        raise ValueError('Outputs must be in a new independent project experiment')
    if output.exists():
        raise ValueError('Output already exists; no overwrite or retry in place')
    paths = [args.input, args.reference] + [path for path in [args.b_fit, args.support] if path is not None]
    if any(output == path.resolve() or output in path.resolve().parents for path in paths):
        raise ValueError('Inputs cannot be inside the new output directory')
    output.mkdir(parents=True)
    sources = {}
    try:
        sources = {str(path.resolve()): digest(path) for path in [args.input, args.reference]}
        reference = read(args.reference)
        origin, axis, segment, wall_segment = validated_reference(reference, args.input)
        save(output / 'A_reference_verified_before_B.json', {'reference_sha256': digest(args.reference), 'source_hash_verified': True, 'provenance_is_declaration_not_independent_identity_proof': True})
        model = load_mesh(args.input, reference['source_to_mm'])
        result = {'operation': args.operation, 'status': 'in_progress', 'source_hashes': sources, 'strict_reconstruction_accepted': False, 'requires_external_A_identity_visibility_and_full_B_static_validation': True, 'GT_used': False, 'path_checks': False, 'source_topology': require_volume(model)}
        if args.operation in ['audit', 'edit']:
            if reference.get('input_role') != 'existing_A':
                raise ValueError('Audit/edit requires unedited existing-A input')
            clearance = aperture_clearance(model, origin, axis, segment)
            if clearance <= 0:
                raise ValueError('No finite local opening; missing-hole recovery is a different method')
            check = check_channel(model, origin, axis, .9 * clearance, segment)
            result['existing_opening'] = {'full_slab_minimum_radius_mm': clearance, 'probes': check}
            if not check['all_clear']:
                raise ValueError('Existing finite channel was not confirmed')
        if args.operation == 'audit':
            if args.b_fit is not None or args.support is not None:
                raise ValueError('A-only audit must not receive B/support inputs')
        else:
            if args.b_fit is None:
                raise ValueError('Post-freeze B fit required')
            sources[str(args.b_fit.resolve())] = digest(args.b_fit)
            radius = read(args.b_fit)['radius_mm']
            if args.operation == 'edit':
                if args.support is None:
                    raise ValueError('Existing geometrically justified support body in mm required')
                sources[str(args.support.resolve())] = digest(args.support)
                support = load_mesh(args.support)
                model, result['edit_bounds'] = bounded_edit(model, support, origin, axis, radius, segment)
                np.savez_compressed(output / 'edited_float64_mm.npz', vertices=model.vertices, faces=model.faces)
            elif reference.get('input_role') != 'B_edited_A' or reference.get('cutter_sections') != 256 or reference.get('cutter_phase_degrees') != 0:
                raise ValueError('Export requires known 256-sided, zero-phase cylindrical Boolean provenance in this local basis')
            result['nominal_diameter_mm'] = 2 * radius
            result['float64_expanded_channel'] = check_channel(model, origin, axis, radius, segment)
            result['export'] = export_safe(model, origin, axis, radius, segment, wall_segment, output)
        if any(digest(path) != checksum for path, checksum in sources.items()):
            raise ValueError('Source changed during processing')
        result['status'] = 'A_only_channel_audited' if args.operation == 'audit' else 'geometry_candidate_requires_external_acceptance'
        save(output / 'result.json', result)
        save(output / 'frozen_result.json', {'files': {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()}})
        return 0
    except Exception as error:
        save(output / 'result.json', {'status': 'stopped', 'reason': str(error), 'source_hashes': sources, 'strict_reconstruction_accepted': False, 'partial_outputs_not_accepted': True})
        return 2


def install_guard(output):
    sys.path.insert(0, str(PROJECT / 'experiments/interface_batch_v2/scripts'))
    from worker_paths import outside_workspace, private_file, private_roots
    denied = private_roots()
    output = output.resolve()
    def guard(event, arguments):
        if event != 'open' or not arguments or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        if 'scoring_only' in path.parts or 'scoring' in path.parts or path.name in ['ground_truth.json', 'camera.json', 'fit.json'] or path.suffix.lower() in ['.png', '.jpg'] or private_file(path, denied):
            raise PermissionError(f'No GT or image-pose input: {path}')
        flags = arguments[2] if len(arguments) > 2 else 0
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC) and outside_workspace(path, output):
            raise PermissionError(f'Only new output writable: {path}')
    sys.addaudithook(guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operation', choices=['audit', 'edit', 'export'], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--b-fit', type=Path)
    parser.add_argument('--support', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    install_guard(args.output)
    try:
        code = run(args)
    except Exception as error:
        print(str(error), file=sys.stderr)
        code = 2
    raise SystemExit(code)


if __name__ == '__main__':
    main()
