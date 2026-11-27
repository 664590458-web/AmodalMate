import csv

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from prepare import HERE, HOUSE, digest, read, save
from channel_geometry import solid


def main():
    prediction = HERE / 'selection_v2'
    freeze = read(prediction / 'prediction_frozen.json')
    for name, checksum in freeze['files'].items():
        if digest(prediction / name) != checksum:
            raise ValueError('Prediction changed after freeze')
    output = HERE / 'independent_scoring_v1'
    output.mkdir(exist_ok=False)
    scoring = HOUSE / 'cases/housing_001/scoring_only'
    truth = read(scoring / 'ground_truth.json')
    arrays = np.load(scoring / 'A_true.npz', allow_pickle=False)
    target = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    target.vertices = target.vertices @ np.asarray(truth['A_to_B_R']).T + truth['A_to_B_t_mm']
    scene = trimesh.load(prediction / 'assembly_metres.glb', force='scene', process=False)
    matrix, geometry = scene.graph['A_housing']
    predicted = scene.geometry[geometry].copy()
    predicted.apply_transform(matrix)
    predicted.apply_scale(1000.)
    predicted_solid, target_solid = solid(predicted), solid(target)
    intersection = abs(float((predicted_solid ^ target_solid).volume()))
    union = abs(float(predicted_solid.volume())) + abs(float(target_solid.volume())) - intersection
    count = 100000
    pred_points = trimesh.sample.sample_surface(predicted, count, seed=42)[0]
    target_points = trimesh.sample.sample_surface(target, count, seed=43)[0]
    pred_to_target = cKDTree(target_points).query(pred_points, workers=4)[0]
    target_to_pred = cKDTree(pred_points).query(target_points, workers=4)[0]
    report = dict(prediction_frozen_before_GT=True, GT_used_for_selection=False,
        prediction_manifest_sha256=digest(prediction / 'prediction_frozen.json'),
        target_sha256=digest(scoring / 'A_true.npz'), target_pose_sha256=digest(scoring / 'ground_truth.json'),
        frame='Known B native frame in mm; source GT transform applied only by scoring process',
        registration_optimized=False, GT_selected_pose=False,
        volume_iou=intersection / union, predicted_volume_mm3=float(predicted.volume), GT_volume_mm3=float(target.volume),
        volume_relative_error=(float(predicted.volume) - float(target.volume)) / float(target.volume),
        predicted_extents_Bframe_mm=predicted.extents.tolist(), GT_extents_Bframe_mm=target.extents.tolist(),
        bbox_center_offset_Bframe_mm=(predicted.bounds.mean(0) - target.bounds.mean(0)).tolist(),
        bbox_center_offset_norm_mm=float(np.linalg.norm(predicted.bounds.mean(0) - target.bounds.mean(0))),
        sampled_symmetric_surface_mean_mm=float((pred_to_target.mean() + target_to_pred.mean()) / 2),
        sampled_bidirectional_surface_p95_mm=float(np.quantile(np.r_[pred_to_target, target_to_pred], .95)),
        surface_metric_sample_count_per_mesh=count, sample_seeds=[42, 43],
        surface_metric_limit='Sample-to-sample nearest-neighbor approximation, not exact Chamfer or Hausdorff; includes sampling error.',
        rotation_error='unavailable: generated A and source CAD do not share an intrinsic coordinate frame',
        true_interface_recovery_certified=False,
        note='Static containment and generated-shape recovery are separate. Fixed-frame scores include both shape error and assembly-position ambiguity. No prediction is changed from scoring.')
    save(output / 'metrics.json', report)
    with (output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'value', 'unit'])
        for name, unit in [('volume_iou', 'ratio'), ('predicted_volume_mm3', 'mm3'), ('GT_volume_mm3', 'mm3'),
            ('volume_relative_error', 'ratio'), ('bbox_center_offset_norm_mm', 'mm'),
            ('sampled_symmetric_surface_mean_mm', 'mm'), ('sampled_bidirectional_surface_p95_mm', 'mm')]:
            writer.writerow([name, report[name], unit])
    for name, checksum in freeze['files'].items():
        if digest(prediction / name) != checksum:
            raise ValueError('Scoring changed predictions')
    print(report)


if __name__ == '__main__':
    main()
