import argparse
import copy
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from config import HERE, RUN as SOURCE, SUP, digest, freeze_sources, manifest, object_hash, read, save, verify
from edit_policy import VERSION, policy_record
from gate import RepairSupervisor
from sphere_runtime import SphereBackend, SphereController, SphereMemory, register_tools


DESTINATION = HERE / 'region_policy_continuation_v2'
RUN = DESTINATION / 'run'


def revised_state(contract, state):
    contract, state = copy.deepcopy(contract), copy.deepcopy(state)
    if state['status'] != 'paused_needs_evidence':
        raise ValueError('Expected the explicitly paused parent run')
    latest = next(row for row in state['attempts'] if row['id'] == state['current']['repair'])
    if latest['status'] != 'rejected' or state['current']['assembly'] is not None:
        raise ValueError('Expected a rejected repair before assembly')
    contract['edit_region_policy'] = policy_record()
    contract['continuation'] = dict(source_run=str(SOURCE), authorization='User requested continue after disabling fixed edit-region rejection.',
        no_new_MM_or_TRELLIS=True, source_failure_retained=True)
    state['contract_hash'] = object_hash(contract)
    state['status'] = 'active'
    state['events'].append(dict(kind='user_authorized_policy_revision', status='completed',
        policy=VERSION, source_run=str(SOURCE), previous_stop_reason=state.pop('stop_reason', None),
        accepted_stages_preserved=True, old_attempts_unchanged=True,
        geometry_edited_by_main=False, next_action='Independent numeric revalidation and external agent review of unchanged repair.'))
    return contract, state


def copy_directory(source, destination):
    subprocess.run(['cp', '-a', '--reflink=auto', str(source), str(destination)], check=True)


def initialize():
    from mating import repair_check

    policy_release = HERE / 'policy_revisions' / VERSION / 'release_v2.json'
    for filename, checksum in read(policy_release)['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Previously approved policy code changed: ' + filename)
    source_state = read(SOURCE / 'state.json')
    for attempt in source_state['attempts']:
        verify(SOURCE / attempt['id'], attempt['files'])
    if any(row.get('status') == 'started' for row in source_state['events']):
        raise ValueError('Unresolved diagnostic transaction')
    source_journal = read(SOURCE / 'agent_run/journal.json')
    if any(row.get('status') == 'started' for row in source_journal['tools']):
        raise ValueError('Unresolved agent transaction')
    original = {name: digest(SOURCE / name) for name in ('state.json', 'contract.json', 'release.json', 'inputs.json')}
    contract, state = revised_state(read(SOURCE / 'contract.json'), source_state)
    DESTINATION.mkdir(exist_ok=False)
    RUN.mkdir()
    for name in ('attempts', 'diagnostics', 'input_A', 'input_B'):
        copy_directory(SOURCE / name, RUN / name)
    shutil.copy2(SOURCE / 'inputs.json', RUN / 'inputs.json')
    copy_directory(HERE / 'memory', DESTINATION / 'memory')
    for path in (DESTINATION / 'memory/learned').glob('*/record.json'):
        record = read(path)
        code = Path(record['code_path'])
        if code.is_relative_to(HERE / 'memory'):
            record['code_path'] = str(DESTINATION / 'memory' / code.relative_to(HERE / 'memory'))
            save(path, record, replace=True)
    save(RUN / 'contract.json', contract)
    save(RUN / 'state.json', state)
    independence = read(SOURCE / 'independence.json')
    independence.update(continuation=True, source_run=str(SOURCE), policy_revision=VERSION,
        main_session_role='Explicit policy migration and unchanged-mesh numeric revalidation only; no geometry repair or acceptance override.',
        predictions_reused=True, new_generation_authorized=False)
    save(RUN / 'independence.json', independence)
    save(DESTINATION / 'authorization.json', dict(user_request='继续', date='2026-10-22',
        policy_request='取消固定编辑区域保护，不再因越界中止', source_hashes=original,
        source_run=str(SOURCE), MM_reused=True, TRELLIS_reused=True,
        external_agent_decides_reviews_and_assembly=True, original_failures_not_overwritten=True))
    memory = SphereMemory(DESTINATION / 'memory', 'spherical_socket_ball')
    engine = RepairSupervisor(RUN, memory)
    backend = SphereBackend(engine, None, False)
    previous = engine.latest('repair')
    identity = 'attempts/repair_%03d' % sum(row['stage'] == 'repair' for row in state['attempts'])
    (RUN / identity).mkdir()
    attempt = dict(id=identity, stage='repair', operation='policy_revalidation',
        parameters=dict(policy=VERSION, source_attempt=previous['id']), method_id=None, issue_id=None,
        dependencies=engine.dependencies('repair'), status='running',
        signature=object_hash([VERSION, previous['files'], contract]), files={}, rework_plan=None,
        learned_method_id=previous.get('learned_method_id'), geometry_changed=False)
    engine.state['attempts'].append(attempt)
    engine.state['current']['repair'] = identity
    engine.commit()
    root = backend.prepare(attempt, previous)
    sources = ['outputs/stage_repair/repaired.npz', 'outputs/stage_repair/A_repaired.ply',
        'outputs/solid_repair_final/raw.npz', 'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply']
    for name in sources:
        if digest(root / name) != digest(backend.root(previous) / name):
            raise ValueError('Migration changed prediction geometry: ' + name)
    result = repair_check(root, export_model=False)
    save(root / 'outputs/stage_repair/results.json', result, replace=True)
    save(root / 'worker_result.json', dict(completed=True, result=dict(stage='repair', passed=result['passed'],
        policy=VERSION, geometry_changed=False, independent_numeric_revalidation=True)))
    save(RUN / identity / 'policy_provenance.json', dict(source_run=str(SOURCE), source_attempt=previous['id'],
        copied_geometry_sha256={name: digest(root / name) for name in sources},
        original_repair_result_sha256=digest(backend.root(previous) / 'outputs/stage_repair/results.json'),
        main_session_acceptance_override=False, external_agent_review_pending=True))
    inspection = backend.finish(attempt, True)
    if inspection['hard_pass'] is not True:
        raise ValueError('Policy revalidation failed independent hard checks')
    save(RUN / 'release.json', dict(files=freeze_sources(), memory_catalog_sha256=digest(memory.directory / 'catalog.json'),
        source_policy_release_sha256=digest(policy_release), original_run_rehashed=False,
        source_run=str(SOURCE), policy=VERSION))
    verify(SOURCE, original)
    save(DESTINATION / 'initialization.json', dict(status='awaiting_external_agent_review',
        result=inspection, source_unchanged=True, source_hashes=original))
    return inspection


def executor():
    release = read(RUN / 'release.json')
    for filename, checksum in release['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen continuation runtime changed: ' + filename)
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
            raise ValueError('No automatic resume after a new pause')
        try:
            result = controller.live(False)
            print(json.dumps(dict(status=result['status'], no_main_session_geometry_takeover=True)))
        except Exception as error:
            save(DESTINATION / 'runner_failure.json', dict(error_class=type(error).__name__,
                status=controller.engine.state['status'], automatic_retries=0), replace=True)
            raise


if __name__ == '__main__':
    main()
