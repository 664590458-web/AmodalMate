import argparse
from pathlib import Path
import time

import numpy as np
import trimesh

from common import OLD, PILOT, ROOT, digest, geometry, guard, load, read, save


def main(attempt):
    guard(True)
    validation = read(attempt/'validation.json')
    if validation['status'] != 'local_support_passed_exploratory':
        raise ValueError('Trusted A validation required')
    candidate = validation['candidate']
    case = attempt.parents[1].name
    freeze = read(attempt.parents[1]/'input_freeze.json')
    for name, expected in freeze['source_files'].items():
        if digest(name) != expected:
            raise ValueError('Frozen original input changed')
    output = attempt/'assembly'
    output.mkdir(exist_ok=False)
    save(output/'A_freeze_before_B.json', dict(candidate=candidate, mesh_sha256=digest(candidate['mesh_source']),
                                               validation_sha256=digest(attempt/'validation.json'), GT_used=False))
    method = geometry()
    experiment = load('experiment', PILOT/'missing_bore_v1/scripts/experiment.py')
    experiment.save = save
    shared = load('common', PILOT/'scripts/common.py')
    search = load('adaptive_search', PILOT/'scripts/search.py')
    search.save = save
    construction = load('adaptive_assembly', PILOT/'missing_bore_v1/scripts/construct.py')
    cleanup = load('adaptive_collinear', PILOT/'followup_repair_v2/scripts/collinear_face.py')
    mating_path = OLD/'cases'/case/'inputs/B_full.ply'
    mating_hash = digest(mating_path)
    fitting = read(mating_path.with_name('B_fit.json'))
    mating = trimesh.load(mating_path, force='mesh', process=False)
    radius = fitting['radius_mm']
    started = time.monotonic()
    result = dict(status='rejected', static_pass=False, GT_used=False, visible_protection='deferred_not_passed',
                  candidate_id=candidate['id'], evaluations_count=0, true_recovery_claimed=False)
    try:
        if radius + .001 >= candidate['support_radius_mm']:
            raise ValueError('B exceeds frozen A support')
        source = method.load_mesh(candidate['mesh_source'])
        sections = max(256, 2 ** int(np.ceil(np.log2(np.pi / np.arccos(1 - .0005 / radius)))))
        transform = np.eye(4)
        transform[:3, :3] = method.basis(candidate['axis'])
        transform[:3, 3] = np.asarray(candidate['origin_mm']) + np.mean(candidate['edit_segment_mm'])*np.asarray(candidate['axis'])
        cutter = method.solid(trimesh.creation.cylinder(radius=radius, height=np.ptp(candidate['edit_segment_mm']),
                                                       sections=sections, transform=transform))
        before = method.solid(source)
        after = before-cutter
        if abs(float(((before-after)-cutter).volume())) > 1e-6:
            raise ValueError('B editing outside cutter')
        mesh = method.from_solid(after)
        if np.any(mesh.area_faces == 0):
            mesh, cleanup_record = cleanup.repair(mesh)
        method.require_volume(mesh)
        exported = method.export_safe(mesh, candidate['origin_mm'], candidate['axis'], radius,
                                      candidate['edit_segment_mm'], candidate['wall_segment_mm'], output)
        save(output/'export.json', exported)
        model = trimesh.load(exported['path'], force='mesh', process=False)
        model.apply_scale(1000)
        interval, evaluate, placement = search.geometry_evaluator(model, mating, fitting, candidate, exported['passed'])
        poses = search.pose_search(interval, evaluate)
        save(output/'poses.json', poses)
        result.update(status='bore_repaired_no_static_assembly', evaluations_count=poses['evaluations_count'],
                      accepted_count=poses['accepted_count'], A_model=exported['path'], edit_volume_mm3=abs(float((before-after).volume())))
        if poses['best'] and poses['best']['static_pass']:
            checked = construction.assembly_export(exported['path'], mating, candidate, fitting, poses['best'], placement, method, search, output)
            result.update(static_pass=checked['static_pass'], assembly=checked['assembly'],
                          raw_B_overlap_mm3=checked['full_B_raw_overlap_mm3'], numerical_B_overlap_mm3=checked['full_B_numerical_overlap_mm3'])
            if checked['static_pass']:
                result['status'] = 'static_assembly_passed_exploratory'
    except (ValueError, RuntimeError, AssertionError) as error:
        result['reason'] = str(error)[:2000]
    if digest(mating_path) != mating_hash or result['evaluations_count'] > 312:
        raise ValueError('B immutability or search budget violation')
    result.update(B_unchanged=True, seconds=time.monotonic()-started)
    save(output/'result.json', result)
    print(result['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    if not args.attempt.resolve().is_relative_to(ROOT):
        raise ValueError('Independent experiment paths only')
    main(args.attempt)
