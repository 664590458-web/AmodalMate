import hashlib
import json
from pathlib import Path

import numpy as np


VERSION = 'review_diagnostics_v1'
MESH_PATHS = {'trellis': 'outputs/G4/raw.npz',
    'cleanup': 'outputs/official_geometry_standard/G4/raw.npz',
    'scale': 'outputs/official_geometry_standard/G4/raw.npz',
    'solid': 'outputs/solid_repair_final/raw.npz',
    'repair': 'outputs/stage_repair/repaired.npz'}


def weighted_quantile(values, weights, quantile):
    order = np.argsort(values)
    return float(np.interp(quantile * weights.sum(), np.cumsum(weights[order]), values[order]))


def color_regions(pixels, color, tolerance, rows):
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8 or type(tolerance) is not int or not 0 <= tolerance <= 64:
        raise ValueError('Use byte RGB pixels and a bounded integer tolerance')
    if len(color) != 3 or any(type(value) is not int or not 0 <= value <= 255 for value in color):
        raise ValueError('Color channels must be bytes')
    reference = np.asarray(color, dtype=np.int16)
    if pixels.ndim != 3 or pixels.shape[2] < 3 or reference.shape != (3,):
        raise ValueError('RGB images and three signed comparison channels are required')
    mask = np.max(np.abs(pixels[:, :, :3].astype(np.int16) - reference), axis=2) <= tolerance
    selected = []
    for row in rows:
        if type(row) is not int or not 0 <= row < mask.shape[0]:
            raise ValueError('Requested row is outside the image')
        transitions = np.diff(np.pad(mask[row].astype(np.int8), (1, 1)))
        selected.append(dict(row=row, spans=[[int(start), int(stop - 1)] for start, stop in
            zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))]))
    return dict(pixel_count=int(mask.sum()), rows=selected, comparison_dtype='int16')


def validate_measurements(measurements):
    if not isinstance(measurements, list) or not 1 <= len(measurements) <= 12:
        raise ValueError('Use one to twelve checks for one named question')
    seen = set()
    for check in measurements:
        if not isinstance(check, dict) or not isinstance(check.get('id'), str) or not check['id']:
            raise ValueError('Each measurement needs a stable id')
        if check['id'] in seen:
            raise ValueError('Measurement ids must be unique')
        seen.add(check['id'])
        kind = check.get('kind')
        fields = {'id', 'kind', 'defect_id'}
        if kind == 'color_regions':
            fields |= {'image', 'color', 'tolerance', 'rows'}
            if check.get('image') not in ('observed', 'mm'):
                raise ValueError('Only observed A or current MM may be measured')
            color = check.get('color')
            if not isinstance(color, list) or len(color) != 3 or any(type(value) is not int or not 0 <= value <= 255 for value in color):
                raise ValueError('Color needs three byte values')
            if type(check.get('tolerance', 0)) is not int or not 0 <= check.get('tolerance', 0) <= 64:
                raise ValueError('Color tolerance must be between zero and 64')
            if not isinstance(check.get('rows', []), list) or len(check.get('rows', [])) > 128:
                raise ValueError('Use at most 128 explicit image rows')
        elif kind == 'planes':
            fields |= {'bounds', 'direction', 'normal_cosine'}
            bounds = np.asarray(check.get('bounds'), dtype=float)
            direction = np.asarray(check.get('direction'), dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not np.all(bounds[1] > bounds[0]):
                raise ValueError('Plane selection needs finite ordered three-dimensional bounds')
            if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
                raise ValueError('Plane direction must be a finite nonzero vector')
            if not .5 <= float(check.get('normal_cosine', .9)) <= .999:
                raise ValueError('Declare a bounded normal-alignment selection')
        elif kind == 'sections':
            fields |= {'normal', 'offsets'}
            normal = np.asarray(check.get('normal'), dtype=float)
            offsets = check.get('offsets')
            if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
                raise ValueError('Section normal must be finite and nonzero')
            if not isinstance(offsets, list) or not 1 <= len(offsets) <= 12 or not np.isfinite(offsets).all():
                raise ValueError('Use at most twelve finite plane offsets')
        elif kind != 'mesh_integrity':
            raise ValueError('Unknown fixed diagnostic')
        if set(check) - fields:
            raise ValueError('Unknown measurement fields')


class MeshMeasurements:
    def __init__(self, vertices, faces, source):
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                or len(faces) == 0 or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError('Finite vertices and nonempty indexed triangles are required')
        self.vertices, self.faces, self.source = vertices, faces, source
        self._triangles = None
        self._mesh = None

    def triangles(self):
        if self._triangles is None:
            centers = np.empty((len(self.faces), 3), dtype=np.float64)
            normals = np.empty_like(centers)
            areas = np.empty(len(self.faces), dtype=np.float64)
            for start in range(0, len(self.faces), 65536):
                stop = min(start + 65536, len(self.faces))
                triangles = self.vertices[self.faces[start:stop]].astype(np.float64)
                cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                length = np.linalg.norm(cross, axis=1)
                centers[start:stop] = triangles.mean(axis=1)
                normals[start:stop] = cross / np.maximum(length[:, None], 1e-30)
                areas[start:stop] = length / 2
            self._triangles = centers, normals, areas
        return self._triangles

    def mesh(self):
        if self._mesh is None:
            import trimesh
            self._mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        return self._mesh

    def planes(self, check):
        centers, normals, areas = self.triangles()
        bounds = np.asarray(check['bounds'], dtype=float)
        direction = np.asarray(check['direction'], dtype=float)
        direction /= np.linalg.norm(direction)
        region = np.all((centers >= bounds[0]) & (centers <= bounds[1]), axis=1)
        selection = region & (np.abs(normals @ direction) >= check.get('normal_cosine', .9)) & (areas > 0)
        if selection.sum() < 6:
            return dict(status='insufficient_support', sample_count=int(selection.sum())), []
        positions = centers @ direction
        midpoint = (positions[selection].min() + positions[selection].max()) / 2
        sides = [selection & (positions <= midpoint), selection & (positions > midpoint)]
        if any(side.sum() < 3 for side in sides):
            return dict(status='insufficient_opposed_surface_support'), []
        levels = [weighted_quantile(positions[side], areas[side], .5) for side in sides]
        thickness = abs(levels[1] - levels[0])
        if thickness <= 0:
            return dict(status='zero_reference_thickness'), []
        metrics = []
        for index, side in enumerate(sides):
            points, weights = centers[side], areas[side]
            center = np.average(points, weights=weights, axis=0)
            displacement = points - center
            covariance = (displacement * weights[:, None]).T @ displacement / weights.sum()
            eigenvalues, axes = np.linalg.eigh(covariance)
            if eigenvalues[1] <= np.finfo(float).eps * max(float(eigenvalues[-1]), 1e-30):
                return dict(status='degenerate_plane_support'), []
            normal = axes[:, 0]
            selected_faces = np.flatnonzero(side)
            maximum_residual = 0.
            for start in range(0, len(selected_faces), 65536):
                corners = self.vertices[self.faces[selected_faces[start:start + 65536]]].reshape(-1, 3)
                maximum_residual = max(maximum_residual, float(np.abs((corners - center) @ normal).max()))
            support = dict(samples=int(side.sum()), surface_area=float(weights.sum()),
                selection=check, plane_point=center.tolist(), plane_normal=normal.tolist(),
                maximum_residual=maximum_residual, statistic='maximum plane residual over all selected triangle vertices')
            metrics.append(dict(id=check['id'] + '_' + str(index), kind='plane',
                defect_id=check.get('defect_id'), source_mesh_sha256=self.source,
                error=maximum_residual, reference_length=thickness,
                units='native', support=support))
        return dict(status='measured', thickness=thickness, selected_faces=int(selection.sum()),
            excluded_region_faces=int(region.sum() - selection.sum()), acceptance=False), metrics

    def sections(self, check):
        normal = np.asarray(check['normal'], dtype=float)
        normal /= np.linalg.norm(normal)
        tangent = np.eye(3)[np.argmin(np.abs(normal))]
        tangent = np.cross(normal, tangent)
        tangent /= np.linalg.norm(tangent)
        second = np.cross(normal, tangent)
        sections, metrics = [], []
        for offset_index, offset in enumerate(check['offsets']):
            section = self.mesh().section(plane_origin=normal * offset, plane_normal=normal)
            contours = [] if section is None else section.discrete
            records = []
            for loop_index, points in enumerate(contours):
                closed = bool(len(points) > 3 and np.linalg.norm(points[0] - points[-1]) <= 1e-7)
                record = dict(samples=len(points), closed=closed, bounds=np.array([points.min(0), points.max(0)]).tolist())
                records.append(record)
                if not closed:
                    continue
                samples = points[:-1]
                planar = np.column_stack((samples @ tangent, samples @ second))
                matrix = np.column_stack((2 * planar, np.ones(len(planar))))
                solution, unused, rank, singular = np.linalg.lstsq(matrix, np.sum(planar ** 2, axis=1), rcond=None)
                radius_squared = solution[2] + np.sum(solution[:2] ** 2)
                if rank < 3 or radius_squared <= 0:
                    continue
                radius = float(np.sqrt(radius_squared))
                error = float(np.abs(np.linalg.norm(planar - solution[:2], axis=1) - radius).max())
                metrics.append(dict(id=f"{check['id']}_{offset_index}_{loop_index}", kind='circle',
                    defect_id=check.get('defect_id'), source_mesh_sha256=self.source,
                    error=error, reference_length=radius, units='native',
                    support=dict(samples=len(samples), plane_normal=normal.tolist(), plane_offset=offset,
                        statistic='maximum radial residual on the complete section path', contour_index=loop_index,
                        limitation='Contour is not automatically identified as a hole or a genuine material boundary')))
            sections.append(dict(offset=offset, contour_count=len(records), contours=records))
        return dict(sections=sections, acceptance=False,
            limitation='Section-path artifacts must be distinguished from confirmed intersecting material'), metrics


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def execute_request(request):
    validate_measurements(request['measurements'])
    root = Path('/input')
    output = dict(version=VERSION, question=request['question'], geometry_metrics=[], measurements=[],
        automatic_acceptance=False, code_sha256=request['code_sha256'])
    mesh = None
    if any(check['kind'] != 'color_regions' for check in request['measurements']):
        path = root / MESH_PATHS[request['stage']]
        checksum = file_hash(path)
        with np.load(path, allow_pickle=False) as arrays:
            mesh = MeshMeasurements(arrays['vertices'], arrays['faces'], checksum)
        output['source_mesh_sha256'] = checksum
    for check in request['measurements']:
        kind = check['kind']
        if kind == 'color_regions':
            from PIL import Image
            path = root / ('inputs/A_occluded.png' if check['image'] == 'observed' else 'outputs/mm/A_completed.png')
            with Image.open(path) as image:
                pixels = np.asarray(image.convert('RGB'))
            result = color_regions(pixels, check['color'], check.get('tolerance', 0), check.get('rows', []))
            result['image_sha256'] = file_hash(path)
            measured = []
        elif kind == 'planes':
            result, measured = mesh.planes(check)
        elif kind == 'sections':
            result, measured = mesh.sections(check)
        else:
            body = mesh.mesh()
            result, measured = dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                finite=bool(np.isfinite(mesh.vertices).all()), watertight=bool(body.is_watertight),
                winding_consistent=bool(body.is_winding_consistent),
                bounds=body.bounds.tolist(), acceptance=False), []
        output['measurements'].append(dict(id=check['id'], kind=kind, result=result))
        output['geometry_metrics'].extend(measured)
    Path('/work/diagnosis.json').write_text(json.dumps(output, allow_nan=False))


def program(state, role, arguments):
    import review_efficiency_v1
    if not review_efficiency_v1.enabled(state) or arguments.get('bundle') != 'geometry_review_v1':
        raise ValueError('Fixed geometry diagnostics require the frozen review-efficiency policy')
    if set(arguments) - {'bundle', 'question', 'measurements'}:
        raise ValueError('Do not mix fixed diagnostics with custom code or stale evidence')
    question = arguments.get('question')
    if not isinstance(question, str) or not 12 <= len(question) <= 1600:
        raise ValueError('Declare one concrete blocking question')
    measurements = arguments.get('measurements')
    validate_measurements(measurements)
    if role == 'mm' and any(check['kind'] != 'color_regions' for check in measurements):
        raise PermissionError('MM may measure only its images')
    stage = state.next_stage()
    if role not in ('mm', 'trellis', 'assembly') or (stage not in MESH_PATHS and role != 'mm'):
        raise PermissionError('No current authorized geometry for this diagnostic')
    source = Path(__file__).read_text().split('\ndef program(')[0]
    request = dict(question=question, measurements=measurements, stage=stage,
        code_sha256=hashlib.sha256(source.encode()).hexdigest())
    return source + '\nexecute_request(' + repr(request) + ')\n'
