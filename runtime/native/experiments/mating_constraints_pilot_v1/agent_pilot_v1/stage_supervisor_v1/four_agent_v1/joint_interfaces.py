from pathlib import Path
import tempfile

import numpy as np
import trimesh

from common import digest, object_hash, read, save

POLICY = 'joint_AB_interface_selection_v1'


def selection_request(proposal):
    if proposal is None or isinstance(proposal, list):
        return dict(seeds=proposal, selected_ids=None,
            reason='Legacy seed-list proposal in A/B context; target identity still requires agent review.' if isinstance(proposal, list) else None)
    if not isinstance(proposal, dict) or set(proposal) - {'seeds', 'selected_ids', 'reason'}:
        raise ValueError('Joint candidates accept seeds, selected_ids and reason only; not self-authored geometry or success flags')
    seeds, selected, reason = proposal.get('seeds'), proposal.get('selected_ids'), proposal.get('reason')
    if seeds is not None and not isinstance(seeds, list):
        raise ValueError('seeds must be a list of supported geometric proposals')
    if selected is not None and (not isinstance(selected, list) or not 1 <= len(selected) <= 4
            or any(not isinstance(identity, str) or not identity for identity in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('selected_ids must contain one to four distinct measured A candidate ids')
    if (selected is not None or seeds is not None) and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError('Joint selection or seeded proposals require a reason explaining the A and B evidence')
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError('reason must be a nonempty string')
    return dict(seeds=seeds, selected_ids=selected, reason=reason)


def measured_candidates(root, attachment_type, seeds):
    from adapters import candidates
    cache = root / 'cache'
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='joint_measurement_', dir=cache) as directory:
        workspace = Path(directory)
        (workspace / 'outputs').mkdir()
        for name in ('solid_repair_final', 'scale_then_axis_v1'):
            (workspace / 'outputs' / name).symlink_to((root / 'outputs' / name).resolve(), target_is_directory=True)
        return candidates(workspace, attachment_type, seeds)


def candidates(root, attachment_type, proposal=None, persist=True):
    from adapters import inspect_b
    from autonomous import candidates as generic_candidates, uses_generic
    if uses_generic(attachment_type, proposal):
        result = generic_candidates(root, proposal)
        result.update(policy=POLICY, attachment_type=attachment_type, B_used=True,
            A_support_required=True, fit_or_target_identity_certified=False,
            B_features=inspect_b(root, attachment_type))
        if persist:
            save(root / 'outputs/agent_frozen/candidates.json', result)
        return result
    request = selection_request(proposal)
    partner = inspect_b(root, attachment_type)
    measured = measured_candidates(root, attachment_type, request['seeds'])
    pool = measured['candidates']
    selected = request['selected_ids']
    if selected is not None:
        available = {row['id'] for row in pool}
        if not set(selected).issubset(available):
            raise ValueError('Selected interface is not supported by the measured current A geometry')
        pool = [row for row in pool if row['id'] in selected]
    records = [dict(row,
        B_used_for_location=request['seeds'] is not None,
        B_available_to_proposer=True,
        geometry_support_source='measured_A',
        proposal_context='A_and_B' if request['seeds'] is not None else 'automatic_A_measurement',
        selection_context='A_and_B_agent_selection' if selected is not None else 'A_and_B_review_pending') for row in pool]
    result = dict(policy=POLICY, attachment_type=attachment_type, candidates=records,
        A_sha256=measured['A_sha256'], B_sha256=digest(root / 'inputs/B_full.ply'),
        scale_mm_per_native_unit=measured['scale_mm_per_native_unit'],
        B_features=partner, B_used=True, GT_used=False, selection=request,
        A_support_required=True, fit_or_target_identity_certified=False,
        explanation='A measurements and complete B are available together before candidate review; no prior A-only acceptance is required. Location proposals may be B-informed, but numeric support is measured on A.')
    if persist:
        save(root / 'outputs/agent_frozen/candidates.json', result)
    return result


def render_b(root, destination):
    from checks import mesh_evidence
    destination.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    path = destination / 'B_mesh.npz'
    np.savez_compressed(path, vertices=mesh.vertices, faces=mesh.faces)
    mesh_evidence(path, root, destination, native_frame=False)
    return str(destination / 'mesh_views.jpg')


def inspect_candidates(root, destination, attachment_type):
    destination.mkdir(parents=True, exist_ok=True)
    checks = dict(worker_completed=False)
    evidence, media = {}, []
    try:
        checks['worker_completed'] = read(root / 'worker_result.json').get('completed') is True
        frozen = read(root / 'outputs/agent_frozen/candidates.json')
        expected = candidates(root, attachment_type, frozen['selection'], persist=False)
        checks['joint_candidate_provenance_and_measurements'] = object_hash(expected) == object_hash(frozen)
        checks['supported_A_geometry'] = bool(1 <= len(expected['candidates']) <= 4 and all(
            row.get('local_support_verified') is True and row.get('GT_used') is False for row in expected['candidates']))
        checks['B_available_and_unchanged'] = frozen['B_sha256'] == digest(root / 'inputs/B_full.ply')
        checks['GT_not_used'] = frozen.get('GT_used') is False
        evidence = frozen
        media.append(render_b(root, destination / 'B'))
    except Exception as error:
        checks['joint_inspection_completed'] = False
        evidence = dict(error_type=type(error).__name__, reason=str(error)[:1600])
    return dict(checks=checks, hard_pass=all(checks.values()), evidence=evidence, media=media,
        generated_output_is_not_review_acceptance=True, GT_used=False)
