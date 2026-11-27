from itertools import product
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.append(str(Path(__file__).resolve().parent.parent))
from containment_geometry import mesh_from, proper_axis_rotations, solid, structural_frame


def slab_bounds(vertices, edges, axis, lower, upper):
    inside = (vertices[:, axis] >= lower) & (vertices[:, axis] <= upper)
    points = [vertices[inside]]
    start, end = vertices[edges[:, 0]], vertices[edges[:, 1]]
    for plane in (lower, upper):
        crosses = (start[:, axis] < plane) & (end[:, axis] > plane)
        crosses |= (end[:, axis] < plane) & (start[:, axis] > plane)
        delta = end[crosses] - start[crosses]
        fraction = (plane - start[crosses, axis]) / delta[:, axis]
        points.append(start[crosses] + fraction[:, None] * delta)
    points = np.concatenate(points)
    return None if not len(points) else np.array([points.min(0), points.max(0)])


def engagement(vertices, edges, candidate):
    axis = candidate['opening_axis']
    transverse = [index for index in range(3) if index != axis]
    cavity = np.asarray(candidate['bounds_mm'])
    outer = np.array([vertices.min(0), vertices.max(0)])
    overlap = max(0., min(outer[1, axis], cavity[1, axis]) - max(outer[0, axis], cavity[0, axis]))
    required = candidate['minimum_engagement_fraction'] * min(np.ptp(outer[:, axis]), np.ptp(cavity[:, axis]))
    clipped = slab_bounds(vertices, edges, axis, cavity[0, axis], cavity[1, axis])
    contained = clipped is not None and bool(np.all(clipped[0, transverse] >= cavity[0, transverse] - .001)
        and np.all(clipped[1, transverse] <= cavity[1, transverse] + .001))
    return dict(engagement_mm=overlap, required_engagement_mm=required,
        engagement_pass=bool(required > 0 and overlap >= required - .001),
        transverse_envelope_pass=contained,
        clipped_B_bounds_A_mm=None if clipped is None else clipped.tolist(),
        transverse_clearances_mm=None if clipped is None else [
            (clipped[0, transverse] - cavity[0, transverse]).tolist(),
            (cavity[1, transverse] - clipped[1, transverse]).tolist()])


class Evaluator:
    def __init__(self, housing, mating, candidate):
        self.housing = solid(housing)
        self.mating = solid(mating)
        self.vertices = np.asarray(mating.vertices)
        self.edges = np.asarray(mating.edges_unique)
        self.candidate = candidate
        self.cavity = solid(trimesh.creation.box(bounds=np.asarray(candidate['bounds_mm'])))
        self.exact_calls = 0

    def evaluate(self, rotation, translation):
        vertices = (self.vertices - translation) @ rotation
        report = engagement(vertices, self.edges, self.candidate)
        transform = np.column_stack([rotation.T, -rotation.T @ translation])
        mating_local = self.mating.transform(transform)
        collision = self.housing ^ mating_local
        overlap = 0. if collision.is_empty() else abs(float(collision.volume()))
        interior = mating_local ^ self.cavity
        material = 0. if interior.is_empty() else abs(float(interior.volume()))
        self.exact_calls += 1
        report.update(full_B_overlap_mm3=overlap, B_material_in_channel_mm3=material,
            supported_wall_directions=self.candidate['supported_wall_directions'],
            full_B_collision_pass=overlap <= 1e-6)
        report['static_pass'] = bool(report['engagement_pass'] and report['transverse_envelope_pass']
            and report['full_B_collision_pass'] and material > 1e-6
            and self.candidate['supported_wall_directions'] == 4)
        return report


def propose(mating, candidate):
    frame = structural_frame(mating)
    coordinates = mating.vertices @ frame
    center = (coordinates.min(0) + coordinates.max(0)) / 2
    world_center = center @ frame.T
    cavity = np.asarray(candidate['bounds_mm'])
    axis = candidate['opening_axis']
    transverse = [index for index in range(3) if index != axis]
    edges = np.asarray(mating.edges_unique)
    records = []
    seen = set()
    for orientation_index, orientation in enumerate(proper_axis_rotations()):
        local = (coordinates - center) @ orientation.T
        bounds = np.array([local.min(0), local.max(0)])
        shorter = min(np.ptp(bounds[:, axis]), np.ptp(cavity[:, axis]))
        axial = [cavity[:, axis].mean() - bounds[:, axis].mean()]
        for fraction in (1., .5):
            axial.extend([cavity[1, axis] - fraction * shorter - bounds[0, axis],
                          cavity[0, axis] + fraction * shorter - bounds[1, axis]])
        slack = np.maximum(0., np.ptp(cavity, axis=0) - np.ptp(bounds, axis=0))
        for depth_index, depth in enumerate(axial):
            for lateral in product((0., -.45, .45), repeat=2):
                shift = cavity.mean(0) - bounds.mean(0)
                shift[axis] = depth
                shift[transverse] += np.asarray(lateral) * slack[transverse]
                rotation = frame @ orientation.T
                translation = world_center - rotation @ shift
                signature = tuple(np.round(np.r_[rotation.ravel(), translation], 9))
                if signature in seen:
                    continue
                seen.add(signature)
                report = engagement(local + shift, edges, candidate)
                records.append(dict(report, orientation=orientation_index, depth_index=depth_index,
                    lateral_fraction=list(lateral), A_to_B_R=rotation.tolist(), A_to_B_t_mm=translation.tolist(),
                    status='eligible' if report['engagement_pass'] and report['transverse_envelope_pass'] else 'broad_phase_rejected'))
    return records


def search(housing, mating, candidate, progress=None, max_exact=96):
    evaluator = Evaluator(housing, mating, candidate)
    records = propose(mating, candidate)
    eligible = [record for record in records if record['status'] == 'eligible']
    eligible.sort(key=lambda record: (-record['engagement_mm'], sum(abs(value) for value in record['lateral_fraction']),
        record['depth_index'], record['orientation']))
    successful_orientations = set()
    evaluated_per_orientation = {}
    for record in eligible:
        orientation = record['orientation']
        if orientation in successful_orientations or evaluated_per_orientation.get(orientation, 0) >= 4:
            record['status'] = 'not_exactly_tested_budget_or_equivalent_orientation'
            continue
        if evaluator.exact_calls >= max_exact:
            break
        report = evaluator.evaluate(np.asarray(record['A_to_B_R']), np.asarray(record['A_to_B_t_mm']))
        record.update(report, status='exact_evaluated')
        evaluated_per_orientation[orientation] = evaluated_per_orientation.get(orientation, 0) + 1
        if report['static_pass']:
            successful_orientations.add(orientation)
        if progress is not None:
            progress(records, evaluator.exact_calls)
    successes = [record for record in records if record.get('static_pass')]
    successes.sort(key=lambda record: (-record['engagement_mm'], sum(abs(value) for value in record['lateral_fraction']),
        record['depth_index'], record['orientation']))
    return dict(records=records, successes=successes, exact_calls=evaluator.exact_calls,
        tested_poses=len(records), search_exhaustive=False, evaluator=evaluator)
