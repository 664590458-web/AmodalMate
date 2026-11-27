from config import HERE, RUN, digest, freeze_sources, read, save, verify
from edit_policy import VERSION, policy_record
from mating import repair_check


def recheck():
    revision = HERE / 'policy_revisions' / VERSION
    before = revision / 'before'
    original_release = read(before / 'run/release.json')
    for filename, checksum in original_release['files'].items():
        from pathlib import Path
        source = Path(filename)
        archived = before / source.relative_to(HERE) if source.is_relative_to(HERE) else source
        if digest(archived) != checksum:
            raise ValueError('Original release evidence changed: ' + filename)
    for filename in ('state.json', 'contract.json', 'release.json'):
        if digest(RUN / filename) != digest(before / 'run' / filename):
            raise ValueError('Original run changed since policy snapshot')
    state = read(RUN / 'state.json')
    attempt = next(item for item in state['attempts'] if item['id'] == state['current']['repair'])
    verify(RUN / attempt['id'], attempt['files'])
    root = RUN / attempt['id'] / 'workspace/cases/ball_socket_001'
    original_result = read(root / 'outputs/stage_repair/results.json')
    result = repair_check(root, export_model=False)
    for key in ('changed_material_mm3', 'changed_fraction', 'removed_material_mm3',
                'added_material_mm3', 'outside_frozen_edit_region_mm3'):
        if abs(result[key] - original_result[key]) > 1e-8:
            raise ValueError('Recomputed geometry differs from original measurement: ' + key)
    verify(RUN / attempt['id'], attempt['files'])
    inputs = read(RUN / 'inputs.json')
    for side in ('A', 'B'):
        verify(RUN / ('input_' + side), inputs[side])
    report = dict(policy=policy_record(), source_attempt=attempt['id'], old_result=original_result,
        revised_numeric_result=result, original_artifact_manifest_unchanged=True,
        original_run_state_unchanged=True, geometry_changed=False,
        recheck_scope='numeric_repair_gate_only_not_agent_review_or_static_assembly',
        external_agent_called=False, assembly_executed=False, GT_used=False,
        original_status=state['status'], next_step='Explicit versioned continuation, agent review, full-B assembly and GLB validation.')
    save(revision / 'recheck.json', report, replace=True)
    save(revision / 'release_v2.json', dict(files=freeze_sources(), policy=policy_record(),
        original_release_sha256=digest(before / 'run/release.json'),
        original_run_rehashed=False, original_run_restarted=False), replace=True)
    return dict(report=str(revision / 'recheck.json'), old_numeric_pass=original_result['passed'],
        revised_numeric_pass=result['passed'], assembly_executed=False,
        original_run_status=state['status'])


if __name__ == '__main__':
    print(recheck())
