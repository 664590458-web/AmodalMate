import copy

import numpy as np
import trimesh

from autonomous import SurfaceQuery, finite_number, patch
from common import object_hash
from regions import region_solid, solid
from inspection_cache_v1 import difference, difference_volume


def capability_contract():
    return dict(required_in='repair_plan.structure_contract; same existing region/plan approval',
        schema=dict(failure_mode='pose_or_interface | local_geometry | upstream_geometry | uncertain',
            evidence_ids=['current diagnostic/candidate ids'],
            limits=dict(max_removed_mm3='cumulative from original A', max_added_mm3='cumulative from original A',
                max_surface_displacement_mm='sampled bidirectional from original A'),
            protected_features=[dict(kind='material | existing_void | empty_region', reason='evidence-based preservation obligation',
                volumes='same box/sphere schema as repair region', max_changed_mm3='nonnegative'),
                dict(kind='surface', reason='evidence-based preservation obligation',
                    face_indices='original A triangles', max_displacement_mm='nonnegative')]),
        volume_semantics=dict(material='Protect original material inside the declared region from removal.',
            existing_void='Protect declared region minus ORIGINAL accepted solid from filling. The region may also contain original material; this material is not counted as filling.',
            empty_region='Assert the WHOLE declared region is originally empty and protect it from occupation.',
            void='Legacy alias for empty_region, NOT existing_void. No automatic conversion.'),
        bounded_void='existing_void includes exterior air inside the declared region, not only enclosed cavities. Choose meaningful bounded coverage from evidence; no automatic cavity inference.',
        policy='Only local_geometry permits positive change budgets. Other failure modes require zero budgets and unchanged geometry or upstream rework. Derive budgets from evidence, not from the modified output. Protect meaningful body, opening and interface features; permissive budgets are not evidence of preservation.',
        scope='Always against original accepted solid, additionally against retained previous version; never reset cumulative damage by choosing another baseline',
        uncertainty='Original generated A is not GT; numeric preservation is not semantic restoration. Global reviews the adequacy of protections, not only their pass values.')


def validate_contract(value):
    if not isinstance(value, dict) or set(value) != {'failure_mode', 'evidence_ids', 'limits', 'protected_features'}:
        raise ValueError('structure_contract requires failure_mode, evidence_ids, limits and protected_features')
    if value['failure_mode'] not in ('pose_or_interface', 'local_geometry', 'upstream_geometry', 'uncertain'):
        raise ValueError('Classify the measured failure before editing A')
    if not isinstance(value['evidence_ids'], list) or not value['evidence_ids'] or any(not isinstance(item, str) for item in value['evidence_ids']):
        raise ValueError('Structure protection needs current evidence references')
    limits = value['limits']
    if not isinstance(limits, dict) or set(limits) != {'max_removed_mm3', 'max_added_mm3', 'max_surface_displacement_mm'}:
        raise ValueError('Freeze cumulative material and displacement limits before execution')
    for name, number in limits.items():
        finite_number(number, name)
    if value['failure_mode'] != 'local_geometry' and any(number > 0 for number in limits.values()):
        raise ValueError('Pose, uncertain and upstream failures do not authorize local geometry editing')
    guards = value['protected_features']
    if not isinstance(guards, list) or not 1 <= len(guards) <= 16:
        raise ValueError('Specify 1..16 evidence-backed material, existing_void, empty_region or surface protections')
    for guard in guards:
        if not isinstance(guard, dict) or not isinstance(guard.get('reason'), str) or len(guard['reason'].strip()) < 12:
            raise ValueError('Explain why each protected feature must survive')
        kind = guard.get('kind')
        if kind in ('material', 'existing_void', 'empty_region', 'void'):
            if set(guard) != {'kind', 'reason', 'volumes', 'max_changed_mm3'}:
                raise ValueError('A volume guard needs bounded volumes and an explicit tolerance')
            region_solid(dict(coordinate_frame='A_native_mm', volumes=guard['volumes']))
            finite_number(guard['max_changed_mm3'], 'max_changed_mm3')
        elif kind == 'surface':
            if set(guard) != {'kind', 'reason', 'face_indices', 'max_displacement_mm'}:
                raise ValueError('A surface guard needs actual baseline faces and a displacement limit')
            finite_number(guard['max_displacement_mm'], 'max_displacement_mm')
        else:
            raise ValueError('Unknown structure measurement')
    return copy.deepcopy(value)


def samples(mesh):
    vertex_count = len(mesh.vertices)
    total = vertex_count + len(mesh.faces)
    if total <= 2048:
        return np.vstack((mesh.vertices, mesh.triangles_center))
    minimum_indices = mesh.vertices.argmin(axis=0)
    maximum_indices = mesh.vertices.argmax(axis=0)
    axes = np.arange(3)
    minimum = np.asarray(mesh.vertices[minimum_indices, axes]).copy()
    maximum = np.asarray(mesh.vertices[maximum_indices, axes]).copy()
    for start in range(0, len(mesh.faces), 65536):
        centers = mesh.vertices[mesh.faces[start:start + 65536]].mean(axis=1)
        local_minimum = centers.argmin(axis=0)
        local_maximum = centers.argmax(axis=0)
        smaller = centers[local_minimum, axes] < minimum
        larger = centers[local_maximum, axes] > maximum
        minimum[smaller] = centers[local_minimum, axes][smaller]
        maximum[larger] = centers[local_maximum, axes][larger]
        minimum_indices[smaller] = vertex_count + start + local_minimum[smaller]
        maximum_indices[larger] = vertex_count + start + local_maximum[larger]
    indices = np.unique(np.r_[np.linspace(0, total - 1, 2036, dtype=int), minimum_indices, maximum_indices])
    points = np.empty((len(indices), 3), dtype=float)
    vertices = indices < vertex_count
    points[vertices] = mesh.vertices[indices[vertices]]
    points[~vertices] = mesh.vertices[mesh.faces[indices[~vertices] - vertex_count]].mean(axis=1)
    return points


def surface_distance(before, after):
    values = []
    for source, target in ((before, after), (after, before)):
        query = SurfaceQuery(target)
        points = samples(source)
        distances = []
        for offset in range(0, len(points), 128):
            distances.extend(query.closest(points[offset:offset + 128])[1])
        values.append(float(max(distances)))
    return max(values)


def inspect_structure(original, after, contract, previous=None):
    contract = validate_contract(contract)
    baseline, current = solid(original), solid(after)
    removed = difference_volume(baseline, current)
    added = difference_volume(current, baseline)
    displacement = surface_distance(original, after)
    limits = contract['limits']
    checks = dict(cumulative_removed=removed <= limits['max_removed_mm3'] + 1e-6,
        cumulative_added=added <= limits['max_added_mm3'] + 1e-6,
        sampled_bidirectional_displacement=displacement <= limits['max_surface_displacement_mm'] + 1e-8,
        nonvacuous_material_budget=limits['max_removed_mm3'] < abs(float(baseline.volume())),
        nonvacuous_displacement_budget=bool(limits['max_surface_displacement_mm'] < np.linalg.norm(original.extents)))
    measured = []
    after_query = SurfaceQuery(after)
    for index, guard in enumerate(contract['protected_features']):
        kind = guard['kind']
        failures = []
        details = {}
        if kind == 'surface':
            points = np.asarray(patch(original, guard['face_indices'])['points_mm'])
            value = float(after_query.closest(points)[1].max())
            valid = True
            passed = value <= guard['max_displacement_mm'] + 1e-8
            details.update(metric='sampled_surface_displacement', unit='mm', limit=guard['max_displacement_mm'])
            if not passed:
                failures.append('protected_surface_displaced')
        else:
            volume = region_solid(dict(coordinate_frame='A_native_mm', volumes=guard['volumes']))
            supported = abs(float((baseline ^ volume).volume()))
            details.update(baseline_material_mm3=supported, region_volume_mm3=abs(float(volume.volume())),
                unit='mm3', limit=guard['max_changed_mm3'])
            if kind == 'material':
                protected_volume = supported
                value = abs(float((difference(baseline, current) ^ volume).volume()))
                metric = 'original_material_removed'
            elif kind == 'existing_void':
                original_void = volume - baseline
                protected_volume = abs(float(original_void.volume()))
                value = abs(float((current ^ original_void).volume()))
                metric = 'original_void_filled'
            else:
                protected_volume = abs(float(volume.volume()))
                value = abs(float((current ^ volume).volume()))
                metric = 'empty_region_occupied'
                if supported > 1e-6:
                    failures.append('empty_region_contains_original_material')
            if protected_volume <= 1e-6:
                failures.append('no_original_material_in_region' if kind == 'material' else 'no_protectable_empty_volume')
            if guard['max_changed_mm3'] >= protected_volume:
                failures.append('vacuous_protection_limit')
            valid = not failures
            passed = valid and value <= guard['max_changed_mm3'] + 1e-6
            if valid and not passed:
                failures.append('protected_' + metric)
            details.update(metric=metric, protected_volume_mm3=protected_volume)
        checks['feature_%02d' % index] = bool(passed)
        measured.append(dict(feature_index=index, kind=kind, reason=guard['reason'], baseline_support=bool(valid),
            value=value, passed=bool(passed), failure_codes=failures, **details))
    incremental = None
    if previous is not None:
        old = solid(previous)
        incremental = dict(removed_mm3=difference_volume(old, current), added_mm3=difference_volume(current, old))
    return dict(passed=all(checks.values()), checks=checks, contract_hash=object_hash(contract),
        cumulative_from_accepted_solid=dict(removed_mm3=removed, added_mm3=added,
            sampled_surface_displacement_mm=displacement), incremental_from_retained=incremental,
        protected_features=measured, semantic_preservation_not_certified=True,
        original_generation_is_not_ground_truth=True, sampling_is_not_exhaustive=True,
        numerical_measurements_not_agent_pass_claims=True)


def preflight_feedback(result, error):
    features = [row for row in (result or {}).get('protected_features', []) if not row['passed']]
    return dict(reason='Structure protection preflight failed; no geometry edit or approval occurred.'
            if result and not result['passed'] else 'Region preparation or visualization failed; no approval requested.',
        error=error, contract_hash=(result or {}).get('contract_hash'),
        failed_checks=[name for name, passed in (result or {}).get('checks', {}).items() if not passed],
        failed_features=features,
        next_action='Inspect the failed feature and current evidence, then explicitly correct the declaration or escalate. '
            'If protecting pre-existing empty space inside a mixed material/air region, use existing_void; '
            'if asserting the entire region is empty, use empty_region. Do not remove material to make a declaration pass. '
            'Corrected proposals still require preflight and global plan/region approval.')
