from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

from .storage import digest, read, save


POLICY = 'solid_capacity_64m_v1'
ACTIVE_CELLS = 64_000_000
GIB = 1024 ** 3


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        active_cell_limit=ACTIVE_CELLS, minimum_available_memory_gib=160,
        worker_memory_gib=128, inspection_memory_gib=128,
        worker_seconds=3600, inspection_seconds=3600,
        inspection_recovery_sha256=digest(Path(__file__).with_name('solid_inspection.py')),
        minimum_free_disk_gib=40, retained_disk_floor_gib=10,
        pitch_changed=False, gpu_allocation_changed=False)


def enabled(spec):
    value = spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Solid capacity requires its exact frozen binding')
    return True


def available_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Cannot determine available system memory')


def check_resources(root):
    policy = binding()
    memory = available_memory()
    disk = shutil.disk_usage(root).free
    record = dict(available_memory_bytes=memory, free_disk_bytes=disk,
        minimum_available_memory_bytes=policy['minimum_available_memory_gib'] * GIB,
        minimum_free_disk_bytes=policy['minimum_free_disk_gib'] * GIB,
        retained_disk_floor_bytes=policy['retained_disk_floor_gib'] * GIB,
        resource_reservation=False, peak_usage_guaranteed=False)
    record['passed'] = (memory >= record['minimum_available_memory_bytes']
        and disk >= record['minimum_free_disk_bytes'])
    return record


def expanded_execution(spec, payload):
    return (enabled(spec) and payload.get('stage') == 'solid'
        and payload.get('phase') == 'execute' and payload.get('operation') == 'default')


def expanded_worker(spec, payload):
    return (expanded_execution(spec, payload) or (enabled(spec) and payload.get('stage') == 'solid'
        and payload.get('phase') == 'inspect' and payload.get('operation') in ('default', 'reinspect')))


def execution_limits(spec, payload, limits):
    if not expanded_worker(spec, payload):
        return limits
    policy = binding()
    if payload['phase'] == 'inspect':
        return dict(limits, worker_memory_gib=policy['inspection_memory_gib'],
            inspection_seconds=max(limits['inspection_seconds'], policy['inspection_seconds']))
    return dict(limits, worker_memory_gib=policy['worker_memory_gib'],
        worker_seconds=max(limits['worker_seconds'], policy['worker_seconds']))


def disk_fault(root):
    if shutil.disk_usage(root).free < binding()['retained_disk_floor_gib'] * GIB:
        return 'shared_storage'
    return None


def authorized_capacity_retry(state, attempt, operation):
    if not enabled(state.spec) or operation != 'default' or attempt.get('stage') != 'solid':
        return False
    grant = state.data.get('solid_capacity_retry_authorization') or {}
    if (attempt.get('status') != 'technical_blocked' or grant.get('failed_attempt') != attempt['id']
            or grant.get('run') != str(state.directory)
            or grant.get('spec_sha256') != digest(state.directory / 'spec.json')
            or grant.get('next_attempt') != 'solid_%03d' % sum(row['stage'] == 'solid' for row in state.data['attempts'])):
        return False
    fault = next((row for row in state.data.get('engineering_faults', [])
        if row.get('fingerprint') == grant.get('fault_fingerprint') and row.get('attempt') == attempt['id']), None)
    evidence = attempt.get('receipt', {}).get('evidence', {})
    workload = evidence.get('workload', {})
    if (not fault or fault.get('category') != 'workload_exceeded' or evidence.get('category') != 'workload_exceeded'
            or workload.get('spec_sha256') != fault.get('spec_sha256')):
        return False
    prior = workload.get('limits', {}).get('active_cells', ACTIVE_CELLS)
    measured = workload.get('measured', {}).get('active_cells', ACTIVE_CELLS + 1)
    if not prior < measured <= ACTIVE_CELLS or grant.get('old_limit') != prior or grant.get('new_limit') != ACTIVE_CELLS:
        return False
    source = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id'] / 'outputs/official_geometry_standard/G4/raw.npz'
    return (source.is_file() and not source.is_symlink() and source.resolve() == source
        and digest(source) == workload.get('source_sha256') == grant.get('source_sha256'))


def admission(job, stats):
    spec = read(Path(job['run']) / 'spec.json')
    if not enabled(spec) or stats['active_cells'] > ACTIVE_CELLS:
        return
    record = check_resources(Path(job['root']))
    record.update(policy=binding(), active_cells=stats['active_cells'],
        source_sha256=job['source_sha256'], spec_sha256=job['spec_sha256'])
    save(Path(job['root']) / 'outputs/solid_repair_v2/capacity_admission.json', record)
    if not record['passed']:
        raise RuntimeError('SOLID_CAPACITY_RESOURCE: insufficient host memory or disk for expanded extraction; no automatic retry')


@contextmanager
def scope(spec):
    if not enabled(spec):
        yield
        return
    import gpu_solid_v1 as native
    original = native.binding

    def expanded(run=None):
        policy = original(run)
        if run is not None and enabled(read(Path(run) / 'spec.json')):
            policy = dict(policy, active_cell_limit=ACTIVE_CELLS, capacity_binding=binding())
        return policy

    with patch.object(native, 'binding', expanded):
        yield
