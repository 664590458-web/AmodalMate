import argparse
import fcntl
import json
import shutil
import sys

from config import HERE, SUP, RUN, PREVIEW, digest, freeze_sources, manifest, read, save, verify
from contracts import default_contract
from gate import RepairSupervisor, contract_v2
from policy import progress_contract
from independent_runtime import IndependentBackend, IndependentController, IndependentMemory, register_tools


def initialize():
    import numpy as np
    from PIL import Image
    sys.path.append(str(PREVIEW))
    import preview
    proposed = PREVIEW / 'slot_slider_candidate'
    proposal = read(proposed / 'proposal.json')
    for filename, checksum in proposal['source_hashes'].items():
        if digest(filename) != checksum:
            raise ValueError('Approved source changed')
    _, _, meshes, _, _, _, _ = preview.pair(proposal['source_joint'])
    observed = np.asarray(Image.open(proposed / 'A_occlusion_proposal.png').convert('RGB'))
    mask = np.asarray(Image.open(proposed / 'occlusion_mask_proposal.png')) >= 128
    visible = observed.copy()
    visible[mask] = 255
    silhouette = (observed.min(2) < 245) & ~mask
    camera = preview.camera([meshes[1]], [-.8, -2.5, -1.2], resolution=640)
    intent = ('Orange rectangular mechanical block with a recessed rectangular slot on the visible face. '
        'Complete the masked end of the slot and its straight rim consistently with the visible portion. '
        'Preserve the same block, viewpoint and background; no extra parts.')
    contract = progress_contract(contract_v2(default_contract(intent)))
    contract.update(attachment_type='rectangular_recess_or_channel', phase='all_eight_stages_through_static_assembly',
        known_B_contact_face_given=False, selection_bias='User-approved development example; not blind/random test',
        independent_controller_evaluation=True,
        numerical=dict(length_tolerance_mm=.001, collision_volume_mm3=1e-6, minimum_engagement_fraction=.5,
            maximum_local_edit_material_fraction=.05))
    memory = IndependentMemory(HERE / 'memory', contract['attachment_type'])
    memory.initialize()
    engine = RepairSupervisor.create(RUN, contract, memory)
    for name in ('input_A', 'input_B'):
        (RUN / name).mkdir()
    input_A, input_B = RUN / 'input_A', RUN / 'input_B'
    shutil.copyfile(proposed / 'A_occlusion_proposal.png', input_A / 'A_occluded.png')
    shutil.copyfile(proposed / 'occlusion_mask_proposal.png', input_A / 'occluder_mask.png')
    Image.fromarray(visible).save(input_A / 'A_visible_white.png')
    Image.fromarray(silhouette.astype(np.uint8) * 255).save(input_A / 'A_visible_mask.png')
    (input_A / 'prompt.txt').write_text(intent + '\n')
    save(input_A / 'camera.json', dict(span_mm=camera['span_mm'], resolution=640, projection='orthographic'))
    save(input_A / 'observation.json', dict(sample_id='slot_001', fixed_crop_xyxy=[0, 0, 640, 640],
        occluder_bbox_xyxy=proposal['mask_bbox_xyxy'], interface_intent='visible rectangular recessed slot', GT_pose_exported=False))
    save(input_A / 'trellis_crop_override.json', dict(fixed_crop_xyxy=[0, 0, 640, 640]))
    meshes[0].export(input_B / 'B_full.ply', encoding='binary_little_endian')
    save(input_B / 'B_reference.json', dict(units='mm', mutable=False, role='complete_mating_part', contact_face_given=False, GT_pose_given=False))
    save(RUN / 'inputs.json', dict(case_id='slot_001', A=manifest(input_A), B=manifest(input_B), GT_copied=False))
    independence = dict(user_authorized=True, user_request='确认 最好你不要插手',
        user_approval_date='2026-10-21', external_agent_controls_all_stage_decisions=True,
        main_session_runtime_pose_selection=False, main_session_runtime_mesh_repair=False,
        main_session_runtime_tool_patching=False, no_automatic_takeover=True,
        setup_by_main='Approved input preparation and preregistered interface wiring with synthetic checks before any generated result.',
        failure_policy='Preserve agent stop or unresolved/tool/infrastructure failure; distinguish it from geometric impossibility. No human rescue counted as autonomous success.',
        frozen_acceptance=True, GT_available_to_predictor=False,
        generative_model_initial_settings=dict(MM_seed=42, MM_steps=28, TRELLIS_seed=42, TRELLIS_cascade='512_to_1024'),
        resource_policy='Soft usage warnings; only evidence-based new work, no identical rerolls or silent takeover.')
    save(RUN / 'independence.json', independence)
    save(HERE / 'approval.json', dict(independence, preview_proposal_sha256=digest(proposed / 'proposal.json'),
        observed_sha256=digest(input_A / 'A_occluded.png'), mask_sha256=digest(input_A / 'occluder_mask.png')))
    save(RUN / 'release.json', dict(files=freeze_sources(), memory_catalog_sha256=digest(memory.directory / 'catalog.json')))
    save(HERE / 'protected_preview.json', {str(path): digest(path) for path in PREVIEW.rglob('*')
        if path.is_file() and 'cache' not in path.parts})
    return engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'status', 'run'])
    parser.add_argument('--gpu', default='3')
    parser.add_argument('--send', action='store_true')
    arguments = parser.parse_args()
    if arguments.operation == 'init':
        print(initialize().directory)
        return
    contract = read(RUN / 'contract.json')
    memory = IndependentMemory(HERE / 'memory', contract['attachment_type'])
    engine = RepairSupervisor(RUN, memory)
    release = read(RUN / 'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen tools changed; independent run cannot continue')
    if digest(memory.directory / 'catalog.json') != release['memory_catalog_sha256']:
        raise ValueError('Frozen method catalog changed')
    for side in ('A', 'B'):
        verify(RUN / ('input_' + side), read(RUN / 'inputs.json')[side])
    register_tools()
    import agent_transport
    sys.modules['transport'] = agent_transport
    executor = IndependentController(engine, IndependentBackend(engine, arguments.gpu, arguments.send))
    if arguments.operation == 'status' or not arguments.send:
        print(executor.snapshot()[1]['content'][0]['text'])
        return
    with (RUN / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if engine.state['status'] != 'active':
            raise ValueError('No automatic resumption after a stop')
        try:
            result = executor.live(False)
            print(json.dumps(dict(status=result['status'], no_main_session_runtime_takeover=True)))
        except Exception as error:
            save(HERE / 'runner_failure.json', dict(error_class=type(error).__name__,
                stage_state=engine.state['status'], no_automatic_retry=True, no_main_session_takeover=True))
            raise


if __name__ == '__main__':
    main()
