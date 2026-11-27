import argparse
import fcntl
import json
import shutil
import sys

from config import HERE, PREVIEW, RUN, SUP, digest, freeze_sources, manifest, read, save, verify
from contracts import default_contract
from gate import RepairSupervisor, contract_v2
from policy import progress_contract
from sphere_runtime import SphereMemory, SphereBackend, SphereController, register_tools
from edit_policy import policy_record


def initialize():
    import numpy as np
    from PIL import Image

    proposal = read(PREVIEW / 'proposal.json')
    for filename, checksum in proposal['output_hashes'].items():
        if digest(PREVIEW / filename) != checksum:
            raise ValueError('Approved larger-mask preview changed')
    observed = np.asarray(Image.open(PREVIEW / 'A_occluded_proposal.png').convert('RGB'))
    mask = np.asarray(Image.open(PREVIEW / 'occluder_mask.png')) >= 128
    visible = observed.copy()
    visible[mask] = 255
    silhouette = (observed.min(2) < 245) & ~mask
    intent = proposal['proposed_short_prompt']
    contract = progress_contract(contract_v2(default_contract(intent)))
    contract['stages'][0]['rubrics']['target_intent'] = (
        'The masked side plausibly continues the visible spherical concavity and continuous rim; '
        'no filled cap, new central through-hole or additional part. This is visual plausibility, not exact spherical geometry.')
    contract['stages'][1]['rubrics']['target_intent'] = (
        'Multiple views support the accepted socket concavity and rim; a closed bottom is correct. '
        'Topology cleanup is separate from target appearance; a filled cap or unwanted through-hole is not correct.')
    contract.update(attachment_type='spherical_socket_ball', phase='all_eight_stages_through_static_assembly',
        completion_scope='static_assembly_and_GLB_validation_not_GT_recovery', independent_controller_evaluation=True,
        prompt_policy='short_A_interface_description_no_B_dimensions',
        full_case_method_promotion=True, downstream_geometry_adapter='spherical_pair_v1',
        numerical=dict(radial_tolerance_mm=.001, collision_volume_mm3=1e-6, maximum_local_edit_material_fraction=None))
    contract['edit_region_policy'] = policy_record()
    memory = SphereMemory(HERE / 'memory', contract['attachment_type'])
    memory.initialize()
    engine = RepairSupervisor.create(RUN, contract, memory)
    input_a = RUN / 'input_A'
    input_a.mkdir()
    input_b = RUN / 'input_B'
    input_b.mkdir()
    shutil.copyfile(PREVIEW / 'A_occluded_proposal.png', input_a / 'A_occluded.png')
    shutil.copyfile(PREVIEW / 'occluder_mask.png', input_a / 'occluder_mask.png')
    Image.fromarray(visible).save(input_a / 'A_visible_white.png')
    Image.fromarray(silhouette.astype(np.uint8) * 255).save(input_a / 'A_visible_mask.png')
    (input_a / 'prompt.txt').write_text(intent + '\n')
    save(input_a / 'camera.json', dict(span_mm=proposal['camera_selection_only']['span_mm'],
        resolution=640, projection='orthographic'))
    save(input_a / 'observation.json', dict(sample_id='ball_socket_001', fixed_crop_xyxy=[0, 0, 640, 640],
        occluder_bbox_xyxy=proposal['mask_bbox_xyxy'],
        interface_intent='rounded concave socket and rim consistent with the visible side', GT_pose_exported=False))
    save(input_a / 'trellis_crop_override.json', dict(fixed_crop_xyxy=[0, 0, 640, 640]))
    import trimesh
    arrays = np.load(PREVIEW.parent / 'selection_only_v2/tessellation_0.005/B.npz', allow_pickle=False)
    body = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    assert body.is_volume
    body.export(input_b / 'B_full.ply', encoding='binary_little_endian')
    save(input_b / 'B_reference.json', dict(units='mm', mutable=False, role='complete_mating_part',
        contact_face_given=False, GT_pose_given=False, source='Independent complete-B STEP tessellation; no A or assembly transform.'))
    save(RUN / 'inputs.json', dict(case_id='ball_socket_001', A=manifest(input_a), B=manifest(input_b), GT_copied=False))
    save(RUN / 'independence.json', dict(user_authorized=True, phase=contract['phase'],
        external_agent_controls_all_stage_decisions=True, main_session_runtime_takeover=False,
        GT_available_to_predictor=False, B_available_only_after_A_candidates=True,
        preparation_by_main_before_generation=True, resource_policy='progress_first_soft_limits',
        final_endpoint='static assembly plus full-B collision and GLB reload acceptance'))
    save(HERE / 'approval.json', dict(user_request='把这轮删了重新来一次完整流程吧', approval_date='2026-10-22',
        prior_run_deleted=True, predictions_reused=False, fresh_MM_and_TRELLIS_required=True,
        preview_proposal_sha256=digest(PREVIEW / 'proposal.json'),
        masked_input_sha256=digest(input_a / 'A_occluded.png'), mask_sha256=digest(input_a / 'occluder_mask.png'),
        phase=contract['phase'], user_approved_larger_mask=True,
        external_agent_controls_execution_and_review=True,
        main_session_role='Input preparation and tested spherical tool wiring before generation only.',
        no_main_session_runtime_takeover=True, no_GT_recovery_claim_without_scoring=True,
        GT_and_full_A_not_given_to_predictor=True, B_only_after_A_freeze=True))
    save(RUN / 'release.json', dict(files=freeze_sources(), memory_catalog_sha256=digest(memory.directory / 'catalog.json')))
    return engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'status', 'run', 'recheck-policy'])
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--gpu', default='3')
    arguments = parser.parse_args()
    if arguments.operation == 'recheck-policy':
        from policy_recheck import recheck
        print(json.dumps(recheck(), ensure_ascii=False))
        return
    if arguments.operation == 'init':
        print(initialize().directory)
        return
    release = read(RUN / 'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen runtime changed; no silent resume')
    memory = SphereMemory(HERE / 'memory', 'spherical_socket_ball')
    if digest(memory.directory / 'catalog.json') != release['memory_catalog_sha256']:
        raise ValueError('Frozen method catalog changed')
    engine = RepairSupervisor(RUN, memory)
    for side in ('A', 'B'):
        verify(RUN / ('input_' + side), read(RUN / 'inputs.json')[side])
    register_tools()
    executor = SphereController(engine, SphereBackend(engine, arguments.gpu, arguments.send))
    if arguments.operation == 'status' or not arguments.send:
        print(executor.snapshot()[1]['content'][0]['text'])
        return
    sys.path.append(str(SUP / 'slot_slider_independence_v1'))
    import agent_transport
    sys.modules['transport'] = agent_transport
    with (RUN / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if engine.state['status'] != 'active':
            raise ValueError('No automatic resumption after stop')
        try:
            result = executor.live(False)
            print(json.dumps(dict(status=result['status'], scope='full_static_assembly', no_main_session_takeover=True)))
        except Exception as error:
            save(HERE / 'runner_failure.json', dict(error_class=type(error).__name__,
                stage_state=engine.state['status'], no_automatic_retry=True, no_main_session_takeover=True))
            raise


if __name__ == '__main__':
    main()
