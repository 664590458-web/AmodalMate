import argparse
import fcntl
import re
from pathlib import Path

from common import HERE, OUTPUTS, ROLES, STAGES, SUP, copy_tree, digest, frozen_runtime, manifest, read, safe, save, verify
from memory_store import migrate
from state import State


CASES = {
    'ball': dict(source=SUP / 'ball_socket_mm_v1/run', case_id='ball_socket_001',
        attachment_type='spherical_socket_ball', intent='Complete the spherical socket and its rim, following the visible side.'),
    'channel': dict(source=SUP / 'drawer_housing_v1/three_d_continuation_v1/runs/main', case_id='housing_001',
        attachment_type='rectangular_through_channel', intent='Complete the open rectangular housing, following the visible left side and preserving its hollow channel.')}


def initialize(name, revision='v1'):
    if not re.fullmatch(r'v[1-9][0-9]*', revision):
        raise ValueError('Revision must be v followed by a positive integer')
    definition = CASES[name]
    source = definition['source']
    source_state = read(source / 'state.json')
    destination = HERE / 'runs' / (name + '_regression_' + revision)
    if destination.exists():
        raise FileExistsError('Never silently replace or resume a prior regression')
    imports, source_hashes = {}, {}
    for stage in STAGES[:5]:
        selected = next(row for row in reversed(source_state['attempts']) if row['stage'] == stage)
        if selected['status'] != 'accepted':
            raise ValueError('Upstream baseline not accepted: ' + stage)
        verify(source / selected['id'], selected['files'])
        root = source / selected['id'] / 'workspace/cases' / definition['case_id']
        hashes = {relative: checksum for relative, checksum in manifest(root).items()
            if relative.startswith('outputs/') and relative.split('/')[1] in OUTPUTS[stage]}
        if not hashes:
            raise ValueError('Missing upstream artifacts')
        imports[stage] = dict(root=str(root), files=hashes, prior_attempt=selected['id'])
        source_hashes.update({str(root / relative): checksum for relative, checksum in hashes.items()})
    for side in ('A', 'B'):
        copy_tree(source / ('input_' + side), destination / ('input_' + side))
    migrate(HERE / 'memory')
    copy_tree(HERE / 'memory', destination / 'memory')
    for role in ROLES:
        (destination / 'agents' / role).mkdir(parents=True)
    spec = dict(case_id=definition['case_id'], attachment_type=definition['attachment_type'], intent=definition['intent'],
        imports=imports, generation_authorized=False, regression_not_fresh_generation=True, v1_collaboration=True,
        autonomous_tools_v1=True, structure_protection_v1=True, mm_geometry_prior_v1=True, mm_geometry_reasoning_v1=True, transport_retry_v1=True,
        GT_for_prediction=False, B_immutable=True, insertion_path_required=False,
        fixed_2D_region_protection=False, maximum_material_fraction=None,
        numerical=dict(length_tolerance_mm=.001, full_B_collision_mm3=1e-6),
        no_main_session_geometry_takeover=True, initial_seed=42, initial_MM_steps=28, cascade='512_to_1024')
    State.create(destination, spec)
    save(destination / 'inputs.json', {side: manifest(destination / ('input_' + side)) for side in ('A', 'B')})
    for name in ('state.json', 'contract.json', 'release.json'):
        if (source / name).exists():
            source_hashes[str(source / name)] = digest(source / name)
    save(destination / 'source_audit.json', dict(source_run=str(source), files=source_hashes,
        prior_final_repair_and_pose_not_imported=True))
    save(destination / 'release.json', dict(files=frozen_runtime(),
        role_catalogs={role: digest(destination / 'memory' / role / 'catalog.json') for role in ROLES}))
    print(destination)
    return destination


def initialize_approved(preview, gpu, run_name='new_case_v1', resource_limits=None):
    if resource_limits is not None:
        from resource_budget import validate
        resource_limits = validate(resource_limits)
    preview = safe(preview)
    proposal = read(preview / 'proposal.json')
    approval = read(preview / 'user_approval.json')
    if proposal.get('source_precision_audit_required') or proposal.get('analytic_source_gate_pass') is False:
        raise ValueError('Resolve source geometry audit before initializing generation')
    if approval.get('approved') is not True or not approval.get('user_statement') or approval.get('proposal_sha256') != digest(preview / 'proposal.json'):
        raise ValueError('Explicit user approval of this exact preview is required')
    from autonomous import validate_type
    validate_type(proposal.get('attachment_type'))
    if gpu is None:
        raise ValueError('An explicitly assigned GPU is required')
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', run_name):
        raise ValueError('Invalid isolated new-case name')
    destination = HERE / 'runs' / run_name
    if destination.exists():
        raise FileExistsError('Do not replace an existing new-case run')
    for side in ('A', 'B'):
        verify(preview / ('input_' + side), proposal['prediction_input_hashes'][side])
        copy_tree(preview / ('input_' + side), destination / ('input_' + side))
    allowed_a = {'A_occluded.png', 'A_visible_white.png', 'A_visible_mask.png', 'occluder_mask.png',
        'camera.json', 'observation.json', 'trellis_crop_override.json', 'prompt.txt'}
    if set(manifest(destination / 'input_A')) - allowed_a or set(manifest(destination / 'input_B')) - {'B_full.ply', 'B_reference.json'}:
        raise ValueError('Unapproved input files; no full A, GT or source CAD allowed')
    migrate(HERE / 'memory')
    copy_tree(HERE / 'memory', destination / 'memory')
    for role in ROLES:
        (destination / 'agents' / role).mkdir(parents=True)
    spec = dict(case_id=proposal.get('proposed_case_id', proposal.get('case_id')), attachment_type=proposal['attachment_type'],
        intent=(destination / 'input_A/prompt.txt').read_text().strip(), imports={}, generation_authorized=True, v1_collaboration=True,
        autonomous_tools_v1=True, structure_protection_v1=True, mm_geometry_prior_v1=True, mm_geometry_reasoning_v1=True, transport_retry_v1=True,
        gpu=str(gpu), GT_for_prediction=False, B_immutable=True, insertion_path_required=False,
        fixed_2D_region_protection=False, maximum_material_fraction=None,
        numerical=dict(length_tolerance_mm=.001, full_B_collision_mm3=1e-6),
        no_main_session_geometry_takeover=True, initial_seed=42, initial_MM_steps=28, cascade='512_to_1024')
    if proposal['attachment_type'] == 'rectangular_block_in_fixed_recess':
        from exploration import profile
        spec['acceptance_profile'] = profile()
    if proposal['attachment_type'] == 'orthogonal_corner_frame_plate':
        from exploration import corner_profile
        spec['acceptance_profile'] = corner_profile()
        spec['global_generation_seed'] = 42
    if not spec['case_id']:
        raise ValueError('An explicit case id is required')
    if resource_limits is not None:
        spec['resource_limits'] = resource_limits
    State.create(destination, spec)
    save(destination / 'inputs.json', proposal['prediction_input_hashes'])
    save(destination / 'authorization.json', approval)
    save(destination / 'source_audit.json', dict(files={}, source_run='new approved generation; GT stays in selection-only directory'))
    save(destination / 'release.json', dict(files=frozen_runtime(),
        role_catalogs={role: digest(destination / 'memory' / role / 'catalog.json') for role in ROLES}))
    print(destination)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'init-new', 'status', 'run'])
    parser.add_argument('--case', choices=[*CASES, 'new', 'corner'], default='ball')
    parser.add_argument('--preview', type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--revision', default='v1')
    parser.add_argument('--run-name')
    args = parser.parse_args()
    if args.operation == 'init-new':
        if args.preview is None:
            parser.error('--preview is required')
        initialize_approved(args.preview, args.gpu, args.run_name or ('corner_case_' + args.revision if args.case == 'corner' else 'new_case_v1'))
        return
    if args.operation == 'init':
        initialize(args.case, args.revision)
        return
    if not re.fullmatch(r'v[1-9][0-9]*', args.revision):
        parser.error('Invalid revision')
    directory = HERE / 'runs' / (('new_case_' if args.case == 'new' else 'corner_case_') + args.revision if args.case in ('new', 'corner') else args.case + '_regression_' + args.revision)
    if args.run_name:
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', args.run_name):
            parser.error('Invalid isolated run name')
        directory = HERE / 'runs' / args.run_name
    from runtime import Controller
    controller = Controller(directory)
    if args.operation == 'status' or not args.send:
        state = controller.state
        print(dict(status=state.data['status'], role=state.role(), stage=state.next_stage(), pending=state.data['pending']))
        return
    with (directory / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(controller.live())


if __name__ == '__main__':
    main()
