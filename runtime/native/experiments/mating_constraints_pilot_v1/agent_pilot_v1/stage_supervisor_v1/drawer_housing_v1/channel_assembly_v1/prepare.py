import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
HOUSE = HERE.parent
RUN = HOUSE / 'three_d_continuation_v1/runs/main'
TRIAL = HOUSE / 'sheet_removal_trial_v1'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    state = read(RUN / 'state.json')
    for stage in ('mm', 'trellis', 'cleanup', 'scale', 'solid'):
        latest = next(row for row in reversed(state['attempts']) if row['stage'] == stage)
        if latest['status'] != 'accepted':
            raise ValueError('Upstream stage not accepted: ' + stage)
    attempt = next(row for row in reversed(state['attempts']) if row['stage'] == 'solid')
    root = RUN / attempt['id'] / 'workspace/cases/housing_001'
    source = root / 'models/A_solid_repaired_final.glb'
    proof = read(TRIAL / 'channel_characterization_v2/report.json')
    if digest(source) != proof['source_hashes']['GLB']:
        raise ValueError('Stale channel evidence')
    diagnostic = read(proof['source_agent_diagnostic'])['findings']['solid_repair_final/raw.npz']
    if any(len(probe['intersections']) != 4 for axis in ('0', '2') for probe in diagnostic[axis]):
        raise ValueError('Current four-wall support not established')
    if any(probe['intersections'] for probe in diagnostic['1']):
        raise ValueError('Through-axis obstructed')
    candidate = dict(id='A_channel_000', interface_class='rectangular_through_channel',
        opening_axis=1, open_sides=[-1, 1], supported_wall_directions=4,
        bounds_mm=proof['results']['center_plane_rectangle']['bounds_mm'],
        guaranteed_clear_core_mm=proof['results']['frozen_probe_core']['bounds_mm'],
        nominal_box_known_not_completely_clear=True, nominal_box_overlap_mm3=77.092517892923,
        minimum_engagement_fraction=.5, frame=np.eye(3).tolist(),
        source_A=str(source), source_A_sha256=digest(source),
        source_diagnostic_sha256=proof['source_agent_diagnostic_sha256'],
        A_source_units='metres', search_units='mm', B_used=False, GT_used=False,
        probe_counts={axis: len(probes) for axis, probes in diagnostic.items()})
    if (HERE / 'A_candidate_frozen.json').exists():
        if read(HERE / 'A_candidate_frozen.json') != candidate:
            raise ValueError('Candidate already frozen; do not overwrite after B access')
    else:
        save(HERE / 'A_candidate_frozen.json', candidate)
    save(HERE / 'protocol.json', dict(type='development_continuation_not_FJ_comparison',
        A_candidate_sha256=digest(HERE / 'A_candidate_frozen.json'),
        B_fixed=True, B_geometry_immutable=True, A_global_scale_frozen=True,
        GT_for_prediction=False, observation_pose_for_assembly=False,
        static_containment_not_unique_GT_or_snug_contact=True,
        collision_tolerance_mm3=1e-6, numerical_length_tolerance_mm=.001,
        engagement='At least 50% of the shorter A-channel/B-axial span, positive B material inside channel, four-wall transverse support',
        search='24 proper axis rotations; center and two depths from each opening; 3x3 transverse shifts; full-B collision for up to 4 prioritized poses per orientation',
        max_broad_phase_poses=1080, max_exact_poses=96,
        edits_permitted_in_this_first_search=False, insertion_path_checked=False,
        known_method_reused=['solid manifold collision', 'A-only structural freeze', 'complete B rigid search'],
        new_adapter_reason='Five-wall blind-pocket locator is inapplicable to measured four-wall two-ended channel',
        adapter_author='main_session', selection_and_review='external_agent_when_available',
        no_zero_intervention_autonomy_claim=True))
    input_hashes = read(RUN / 'inputs.json')['B']
    for name, checksum in input_hashes.items():
        if digest(RUN / 'input_B' / name) != checksum:
            raise ValueError('B input changed')
    mating = trimesh.load(RUN / 'input_B/B_full.ply', force='mesh', process=False)
    fit = read(RUN / 'input_B/B_reference.json')
    if fit['units'] != 'mm' or fit['mutable']:
        raise ValueError('Expected immutable complete B in millimetres')
    metadata = dict(B_path=str(RUN / 'input_B/B_full.ply'), B_sha256=digest(RUN / 'input_B/B_full.ply'),
        bounds_mm=mating.bounds.tolist(), extents_mm=mating.extents.tolist(),
        vertices=len(mating.vertices), faces=len(mating.faces), volume_mm3=float(mating.volume),
        is_volume=bool(mating.is_volume), fit_metadata=fit, B_transformed=False,
        candidate_frozen_before_geometry_read=True, candidate_sha256=digest(HERE / 'A_candidate_frozen.json'))
    save(HERE / 'B_input_audit.json', metadata)
    save(HERE / 'upstream_acceptance.json', dict(latest_attempt=attempt['id'], review=state['reviews'][-1],
        upstream_accepted=True, controller_status=state['status'],
        note='Upstream controller stopped after all five accepted stages; assembly is separate, not upstream success inflation.'))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
