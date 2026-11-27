import csv
import time

import numpy as np
import trimesh

from channel_geometry import Evaluator, search
from prepare import HERE, RUN, digest, read, save


def main():
    destination = HERE / 'search_v1'
    destination.mkdir(exist_ok=False)
    started = time.monotonic()
    candidate = read(HERE / 'A_candidate_frozen.json')
    audit = read(HERE / 'B_input_audit.json')
    protocol = read(HERE / 'protocol.json')
    if digest(HERE / 'A_candidate_frozen.json') != protocol['A_candidate_sha256']:
        raise ValueError('Frozen candidate changed')
    if digest(candidate['source_A']) != candidate['source_A_sha256'] or digest(audit['B_path']) != audit['B_sha256']:
        raise ValueError('Frozen geometry changed')
    housing_metres = trimesh.load(candidate['source_A'], force='mesh', process=False)
    housing = housing_metres.copy()
    housing.apply_scale(1000.)
    mating = trimesh.load(audit['B_path'], force='mesh', process=False)
    save(destination / 'release.json', {str(HERE / filename): digest(HERE / filename)
        for filename in ['channel_geometry.py', 'run_search.py', 'A_candidate_frozen.json', 'protocol.json']})

    def progress(records, count):
        save(destination / 'progress.json', dict(exact_calls=count,
            elapsed_seconds=time.monotonic() - started, records=records))
        print('Exact checks:', count, 'valid poses:', sum(bool(row.get('static_pass')) for row in records), flush=True)

    result = search(housing, mating, candidate, progress)
    result.pop('evaluator')
    save(destination / 'search.json', result)
    with (destination / 'candidates.csv').open('w', newline='') as stream:
        fields = ['orientation', 'depth_index', 'status', 'engagement_mm', 'required_engagement_mm',
            'transverse_envelope_pass', 'full_B_overlap_mm3', 'B_material_in_channel_mm3', 'static_pass']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['records'])
    summary = dict(static_pass=False, accepted_pose_count=len(result['successes']),
        exact_calls=result['exact_calls'], broad_phase_poses=result['tested_poses'],
        A_geometry_edited=False, A_global_rescale=False, B_geometry_edited=False,
        new_MM_calls=0, new_TRELLIS_calls=0, GT_used=False, path_checked=False,
        contact_or_snug_fit_certified=False, visible_protection='not_recertified',
        elapsed_seconds=time.monotonic() - started, intervention='Main session supplied channel adapter; external agent selected/reviews tool use.')
    if result['successes']:
        selected = result['successes'][0]
        rotation = np.asarray(selected['A_to_B_R'])
        translation = np.asarray(selected['A_to_B_t_mm'])
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation * .001
        housing_metres.visual = trimesh.visual.ColorVisuals(housing_metres, vertex_colors=[236, 142, 42, 255])
        mating.visual = trimesh.visual.ColorVisuals(mating, vertex_colors=[43, 133, 213, 255])
        scene = trimesh.Scene()
        scene.add_geometry(housing_metres, node_name='A_housing', geom_name='A_housing', transform=transform)
        B_transform = np.diag([.001, .001, .001, 1.])
        scene.add_geometry(mating, node_name='B_drawer_fixed', geom_name='B_drawer_fixed', transform=B_transform)
        scene.export(destination / 'assembly_metres.glb')
        reloaded = trimesh.load(destination / 'assembly_metres.glb', force='scene', process=False)
        meshes = {}
        for name in reloaded.graph.nodes_geometry:
            matrix, geometry = reloaded.graph[name]
            mesh = reloaded.geometry[geometry].copy()
            mesh.apply_transform(matrix)
            mesh.apply_scale(1000.)
            meshes[name] = mesh
        reload_A = meshes['A_housing']
        reload_A.vertices = (reload_A.vertices - translation) @ rotation
        reload_B = meshes['B_drawer_fixed']
        export_checks = Evaluator(reload_A, reload_B, candidate).evaluate(rotation, translation)
        export_checks.update(B_max_vertex_error_mm=float(np.max(np.abs(reload_B.vertices - mating.vertices))),
            A_max_local_vertex_error_mm=float(np.max(np.abs(reload_A.vertices - housing.vertices))),
            B_faces_identical=bool(np.array_equal(reload_B.faces, mating.faces)),
            A_faces_identical=bool(np.array_equal(reload_A.faces, housing.faces)),
            A_is_volume=bool(reload_A.is_volume), B_is_volume=bool(reload_B.is_volume))
        save(destination / 'export_validation.json', export_checks)
        save(destination / 'selected_pose.json', selected)
        summary.update(static_pass=bool(selected['static_pass'] and export_checks['static_pass']),
            selected=selected, export_validation=export_checks,
            output_GLB_units='metres')
    summary['elapsed_seconds'] = time.monotonic() - started
    summary['source_A_unchanged'] = digest(candidate['source_A']) == candidate['source_A_sha256']
    summary['source_B_unchanged'] = digest(audit['B_path']) == audit['B_sha256']
    save(destination / 'summary.json', summary)
    print({key: value for key, value in summary.items() if key not in ('selected', 'export_validation')}, flush=True)


if __name__ == '__main__':
    main()
