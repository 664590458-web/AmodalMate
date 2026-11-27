import numpy as np
import trimesh

from prepare import HERE, digest, read, save
from channel_geometry import Evaluator


def main():
    destination = HERE / 'selection_v2'
    destination.mkdir(exist_ok=False)
    decision = read(HERE / 'agent_run/select_decision.json')
    original = read(HERE / 'search_v1/search.json')
    valid = {record['orientation']: record for record in original['successes']}
    chosen = decision['selected_orientation']
    equivalents = sorted(set([chosen] + decision['equivalent_orientations']))
    if chosen not in valid or any(index not in valid for index in equivalents):
        raise ValueError('Selection must use already-tested passing poses')
    selected = valid[chosen]
    save(destination / 'selected_pose.json', selected)
    save(destination / 'preserved_solutions.json', dict(preferred=[valid[index] for index in equivalents],
        other_static_feasible=[record for record in original['successes'] if record['orientation'] not in equivalents],
        unique_pose_certified=False, external_agent_selection=decision))
    candidate = read(HERE / 'A_candidate_frozen.json')
    audit = read(HERE / 'B_input_audit.json')
    if digest(candidate['source_A']) != candidate['source_A_sha256'] or digest(audit['B_path']) != audit['B_sha256']:
        raise ValueError('Input changed')
    housing_metres = trimesh.load(candidate['source_A'], force='mesh', process=False)
    housing = housing_metres.copy()
    housing.apply_scale(1000.)
    mating = trimesh.load(audit['B_path'], force='mesh', process=False)
    rotation = np.asarray(selected['A_to_B_R'])
    translation = np.asarray(selected['A_to_B_t_mm'])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation * .001
    housing_metres.visual = trimesh.visual.ColorVisuals(housing_metres, vertex_colors=[236, 142, 42, 255])
    mating.visual = trimesh.visual.ColorVisuals(mating, vertex_colors=[43, 133, 213, 255])
    scene = trimesh.Scene()
    scene.add_geometry(housing_metres, node_name='A_housing', geom_name='A_housing', transform=transform)
    scene.add_geometry(mating, node_name='B_drawer_fixed', geom_name='B_drawer_fixed', transform=np.diag([.001, .001, .001, 1.]))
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
    checks = Evaluator(reload_A, reload_B, candidate).evaluate(rotation, translation)
    checks.update(B_max_vertex_error_mm=float(np.max(np.abs(reload_B.vertices - mating.vertices))),
        A_max_local_vertex_error_mm=float(np.max(np.abs(reload_A.vertices - housing.vertices))),
        B_faces_identical=bool(np.array_equal(reload_B.faces, mating.faces)),
        A_faces_identical=bool(np.array_equal(reload_A.faces, housing.faces)),
        A_is_volume=bool(reload_A.is_volume), B_is_volume=bool(reload_B.is_volume))
    save(destination / 'export_validation.json', checks)
    summary = dict(static_pass=bool(selected['static_pass'] and checks['static_pass']),
        selection=selected, export_validation=checks, preferred_pose_count=len(equivalents),
        all_feasible_pose_count=len(valid), new_geometry_searches=0, A_edited=False, A_global_scale_changed=False,
        B_edited=False, B_repositioned=False, GT_used=False, path_checked=False,
        snug_contact_or_lock_certified=False, unique_pose_certified=False,
        visible_protection='Upstream silhouette only; full RGB/depth protection not certified',
        previous_loose_selection_preserved=str(HERE / 'search_v1'),
        outer_agent_selected=True, external_final_review_pending=True,
        main_session_intervention='Implemented new channel adapter and exposed B-fit ranking issue; not zero-intervention autonomous success',
        source_A_unchanged=digest(candidate['source_A']) == candidate['source_A_sha256'],
        source_B_unchanged=digest(audit['B_path']) == audit['B_sha256'])
    save(destination / 'summary.json', summary)
    save(destination / 'prediction_frozen.json', dict(GT_access_before_freeze=False,
        source_A_sha256=digest(candidate['source_A']), source_B_sha256=digest(audit['B_path']),
        files={name: digest(destination / name) for name in ['selected_pose.json', 'preserved_solutions.json',
            'assembly_metres.glb', 'export_validation.json', 'summary.json']},
        no_prediction_changes_after_GT_scoring=True))
    print(checks)


if __name__ == '__main__':
    main()
