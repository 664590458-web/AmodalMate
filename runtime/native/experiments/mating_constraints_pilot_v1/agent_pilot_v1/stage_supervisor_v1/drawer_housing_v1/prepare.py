import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[2]
sys.path.insert(0, str(PILOT / 'next_assembly_preview_v1'))
import preview


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    source = PILOT / 'next_assembly_preview_v1/drawer_candidate'
    proposal = source / 'housing_mask_proposal_v1'
    case = HERE / 'cases/housing_001'
    for name in ('inputs', 'scoring_only', 'review'):
        (case / name).mkdir(parents=True, exist_ok=False)
    _, _, meshes, _, _, old_rotation, old_offset = preview.pair('joint_set_16956')
    housing, drawer = meshes[1], meshes[0]
    camera = preview.camera([housing], [1.2, 1.0, -1.1], resolution=640)
    original, identifiers, _ = preview.geometry.render(
        housing.vertices, housing.faces, camera, color=(245, 155, 45))
    assert np.array_equal(original, np.asarray(Image.open(source / 'B_complete.png')))
    mask = np.asarray(Image.open(proposal / 'occlusion_mask.png')) >= 128
    visible = (identifiers >= 0) & ~mask
    observed = np.asarray(Image.open(proposal / 'housing_occluded_proposal.png'))
    assert np.array_equal(observed[~mask], original[~mask])
    white = original.copy()
    white[mask] = 255
    inputs = case / 'inputs'
    Image.fromarray(observed).save(inputs / 'A_occluded.png')
    Image.fromarray(white).save(inputs / 'A_visible_white.png')
    Image.fromarray(visible.astype(np.uint8) * 255).save(inputs / 'A_visible_mask.png')
    shutil.copyfile(proposal / 'occlusion_mask.png', inputs / 'occluder_mask.png')
    drawer.export(inputs / 'B_full.ply', encoding='binary_little_endian')
    write(inputs / 'camera.json', dict(span_mm=camera['span_mm'], resolution=640, projection='orthographic'))
    write(inputs / 'observation.json', dict(sample_id='housing_001', interface_class='rectangular_containment',
        fixed_crop_xyxy=[0, 0, 640, 640], occluder_bbox_xyxy=[230, 325, 415, 510], GT_pose_exported=False,
        prompt_information='Visible rectangular entrance; no hidden dimensions or B geometry in MM'))
    write(inputs / 'trellis_crop_override.json', dict(fixed_crop_xyxy=[0, 0, 640, 640]))
    prompt = ('Orange rectangular mechanical housing with a hollow interior and a wide rectangular opening on the visible front. '
              'Restore the opening and its straight rim in the masked region. Keep the same housing, viewpoint and white background; no extra parts.')
    (inputs / 'prompt.txt').write_text(prompt + '\n')
    write(inputs / 'B_reference.json', dict(units='mm', role='complete_inner_drawer', mutable=False,
        inferred_contact_faces_required=True, source_joint_pose_supplied=False))
    np.savez_compressed(case / 'scoring_only/A_true.npz', vertices=housing.vertices, faces=housing.faces)
    rotation = old_rotation.T
    offset = -old_offset @ old_rotation
    write(case / 'scoring_only/ground_truth.json', dict(A_to_B_R=rotation.tolist(), A_to_B_t_mm=offset.tolist(),
        source_joint='joint_set_16956', pipeline_A='original_body_two', pipeline_B='original_body_one'))
    write(case / 'scoring_only/camera.json', camera)
    shutil.copyfile(source / 'GT_assembly.png', case / 'review/GT_assembly.png')
    shutil.copyfile(proposal / 'mask_comparison.png', case / 'review/approved_inputs.png')
    protected = {str(path): preview.checksum(path) for path in source.rglob('*') if path.is_file()}
    write(HERE / 'protected_preview.json', protected)
    write(HERE / 'approval.json', dict(user_approved=True, user_request='可以的开始吧', date='2026-10-21',
        case='housing_001', pipeline_A='occluded_original_B_housing', pipeline_B='complete_original_A_drawer',
        mask_sha256=preview.checksum(inputs / 'occluder_mask.png'), outside_mask_RGB_unchanged=True,
        occluded_foreground_fraction=float((mask & (identifiers >= 0)).sum() / (identifiers >= 0).sum()),
        no_source_project_changes=True, development_case_not_blind=True))
    print(case)


if __name__ == '__main__':
    main()
