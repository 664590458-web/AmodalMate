import argparse
import copy
import fcntl
import json
from pathlib import Path
import shutil
import sys

from config import HERE, SUP, digest, freeze_sources, object_hash, read, save, verify
from continue_region_v2 import copy_directory
from edit_policy import VERSION, policy_record
from gate import RepairSupervisor
from sphere_runtime import SphereBackend, SphereController, SphereMemory, register_tools


SOURCE = HERE / 'region_policy_continuation_v2/run'
DESTINATION = HERE / 'region_material_policy_continuation_v3'
RUN = DESTINATION / 'run'
REVISION = HERE / 'policy_revisions' / VERSION


def revised_state(contract, state):
    contract, state = copy.deepcopy(contract), copy.deepcopy(state)
    if state['status'] != 'paused_needs_evidence':
        raise ValueError('Expected the explicitly paused V2 run')
    attempts = {row['id']: row for row in state['attempts']}
    repair = attempts[state['current']['repair']]
    assembly = attempts[state['current']['assembly']]
    if repair['status'] != 'accepted' or assembly['status'] != 'rejected':
        raise ValueError('Expected accepted repair and failed assembly; do not synthesize acceptance')
    contract['numerical']['maximum_local_edit_material_fraction'] = None
    contract['edit_region_policy'] = policy_record()
    contract['continuation'] = dict(source_run=str(SOURCE),
        authorization='User approved removal of the 5% material-change hard gate; keep structural, fit and collision validation.',
        no_new_MM_or_TRELLIS=True, source_failure_retained=True,
        historical_attempts_keep_their_original_policy=True,
        next_action='Use the preserved assembly failure and diagnostics, retrieve methods and decide targeted rework. '
            'Rollback to repair if appropriate. Do not repeat unchanged pose search. No geometry is fixed by this policy change.')
    state['contract_hash'] = object_hash(contract)
    state['status'] = 'active'
    state['events'].append(dict(kind='user_authorized_policy_revision', status='completed',
        policy=VERSION, source_run=str(SOURCE), previous_stop_reason=state.pop('stop_reason', None),
        old_attempts_unchanged=True, geometry_edited_by_main=False,
        acceptance_overridden=False, resource_limits_unchanged=True))
    return contract, state


def initialize():
    audit = read(REVISION / 'source_audit.json')
    verify(SOURCE, audit['source_hashes'])
    for filename, checksum in audit['archived_root_sources'].items():
        if digest(filename) != checksum:
            raise ValueError('Archived V2 runtime changed: ' + filename)
    for filename, checksum in read(SOURCE / 'release.json')['files'].items():
        path = Path(filename)
        archived = REVISION / 'before' / path.name if path.parent == HERE else path
        if digest(archived) != checksum:
            raise ValueError('V2 runtime provenance changed: ' + filename)
    state = read(SOURCE / 'state.json')
    for attempt in state['attempts']:
        verify(SOURCE / attempt['id'], attempt['files'])
    journal = read(SOURCE / 'agent_run/journal.json')
    if any(row.get('status') == 'started' for row in state['events'] + journal['tools']):
        raise ValueError('Unresolved previous transaction; do not automatically replay')
    contract, state = revised_state(read(SOURCE / 'contract.json'), state)
    prior_summary = read(SOURCE.parent / 'reports/summary.json')
    contract['continuation']['prior_search_statistics'] = prior_summary['search_statistics']
    contract['continuation']['prior_diagnostic_note'] = (
        'Historical trial repairs were not certified final meshes. Any old 5% rejection is now diagnostic only; '
        'actual support, radial fit, full-B collision and export remain required. '
        'Preserve and reuse prior evidence instead of repeating old metadata queries.')
    state['contract_hash'] = object_hash(contract)
    DESTINATION.mkdir(exist_ok=False)
    RUN.mkdir()
    for name in ('attempts', 'diagnostics', 'input_A', 'input_B'):
        copy_directory(SOURCE / name, RUN / name)
    shutil.copy2(SOURCE / 'inputs.json', RUN / 'inputs.json')
    copy_directory(SOURCE.parent / 'memory', DESTINATION / 'memory')
    for path in (DESTINATION / 'memory/learned').glob('*/record.json'):
        record = read(path)
        code = Path(record['code_path'])
        if not code.is_relative_to(SOURCE.parent / 'memory'):
            raise ValueError('Unexpected method path outside source memory')
        record['code_path'] = str(DESTINATION / 'memory' / code.relative_to(SOURCE.parent / 'memory'))
        save(path, record, replace=True)
    save(RUN / 'contract.json', contract)
    save(RUN / 'state.json', state)
    independence = read(SOURCE / 'independence.json')
    independence.update(source_run=str(SOURCE), policy_revision=VERSION,
        main_session_role='User-authorized policy migration only; no mesh edits, pose selection, rollback or acceptance override.',
        predictions_reused=True, new_generation_authorized=False)
    save(RUN / 'independence.json', independence)
    save(DESTINATION / 'authorization.json', dict(user_request='是的', date='2026-10-22',
        policy_request='5%总修改量仅记录不拦截，保留结构完整性、实际配合和完整B碰撞检查',
        source_run=str(SOURCE), source_hashes=audit['source_hashes'],
        MM_reused=True, TRELLIS_reused=True, original_failures_not_overwritten=True,
        external_agent_decides_reviews_and_assembly=True))
    memory = SphereMemory(DESTINATION / 'memory', 'spherical_socket_ball')
    RepairSupervisor(RUN, memory)
    save(RUN / 'release.json', dict(files=freeze_sources(),
        memory_catalog_sha256=digest(memory.directory / 'catalog.json'),
        source_release_sha256=digest(SOURCE / 'release.json'), source_run=str(SOURCE),
        original_run_rehashed=False, policy=VERSION))
    verify(SOURCE, audit['source_hashes'])
    result = dict(status='active', source_unchanged=True, geometry_unchanged=True,
        external_agent_rework_pending=True, assembly_still_failed=True)
    save(DESTINATION / 'initialization.json', result)
    return result


def executor():
    release = read(RUN / 'release.json')
    for filename, checksum in release['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen V3 runtime changed: ' + filename)
    memory = SphereMemory(DESTINATION / 'memory', 'spherical_socket_ball')
    if digest(memory.directory / 'catalog.json') != release['memory_catalog_sha256']:
        raise ValueError('Frozen method catalog changed')
    engine = RepairSupervisor(RUN, memory)
    for side in ('A', 'B'):
        verify(RUN / ('input_' + side), read(RUN / 'inputs.json')[side])
    register_tools()
    return SphereController(engine, SphereBackend(engine, None, False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'status', 'run'])
    parser.add_argument('--send', action='store_true')
    arguments = parser.parse_args()
    if arguments.operation == 'init':
        print(json.dumps(initialize(), ensure_ascii=False))
        return
    controller = executor()
    if arguments.operation == 'status' or not arguments.send:
        print(controller.snapshot()[1]['content'][0]['text'])
        return
    sys.path.append(str(SUP / 'slot_slider_independence_v1'))
    import agent_transport
    sys.modules['transport'] = agent_transport
    with (RUN / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if controller.engine.state['status'] != 'active':
            raise ValueError('No automatic restart after pause')
        try:
            result = controller.live(False)
            print(json.dumps(dict(status=result['status'], no_main_session_geometry_takeover=True)))
        except Exception as error:
            save(DESTINATION / 'runner_failure.json', dict(error_class=type(error).__name__,
                status=controller.engine.state['status'], automatic_retries=0), replace=True)
            raise


if __name__ == '__main__':
    main()
