from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import time
import uuid

from common import CPU, HERE, SUP, digest, object_hash, read, save
from resident_protocol_v1 import POLICY as RUN_POLICY, request
from unattended_execution_v1 import process_identity, same_process


POLICY = 'shared_resident_pool_v1'
POOL = HERE / 'resident_pool_v1'
FILES = ('resident_pool_v1.py', 'resident_pool_host_v1.py', 'resident_pool_worker_v1.py',
    'resident_pool_queue_v1.py', 'resident_generation_v1.py', 'resident_protocol_v1.py', 'gpu_residency_v1.py')


class LegacyResidentMigrationRequired(RuntimeError):
    pass


def binding(devices=None):
    result = dict(version=POLICY, sources={str(HERE / name): digest(HERE / name) for name in FILES},
        generation_source_sha256=digest(SUP / 'generation.py'), model_cache_only=True,
        device_residency='gpu_weights', retain_allocator_cache=True, exclusive_gpu=False)
    if devices is not None:
        if (not isinstance(devices, dict) or set(devices) != {'mm', 'trellis'}
                or any(not isinstance(v, str) or not v.isascii() or not v.isdecimal()
                       or str(int(v)) != v for v in devices.values())):
            raise ValueError('Expected two role assignments using numeric NVIDIA indices')
        result['reader_devices'] = dict(devices)
        if devices['mm'] == devices['trellis']:
            result.update(device_residency='per_job', retain_allocator_cache=False)
    return result


@contextmanager
def locked(pool, name):
    pool = Path(pool)
    pool.mkdir(parents=True, exist_ok=True)
    with (pool / (name + '.lock')).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def verified_plan(batch):
    from workflow_runtime_v1 import verify_batch
    batch = Path(batch)
    if batch.resolve() != batch or not batch.is_relative_to(HERE / 'batches'):
        raise PermissionError('Only canonical project batches may use the shared resident pool')
    plan = verify_batch(batch)
    if not plan.get('user_statement') or not plan.get('cases'):
        raise PermissionError('Explicit batch authorization is required')
    return plan


def legacy_hosts():
    found = []
    for path in sorted((HERE / 'batches').glob('*/resident_host.json')):
        record = read(path)
        if (same_process(record.get('process'))
                or any(same_process(identity) for identity in record.get('services', {}).values())):
            found.append(dict(batch=str(path.parent), process=record.get('process'), status=record.get('status')))
    return found


def identity(pool=None):
    pool = POOL if pool is None else Path(pool)
    record = read(pool / 'identity.json')
    if record.get('binding') != binding((record.get('binding') or {}).get('reader_devices')) or record.get('root') != str(HERE):
        raise RuntimeError('Resident implementation changed; an explicit idle service upgrade is required')
    return record


def host_record(pool=None):
    pool = POOL if pool is None else Path(pool)
    configured = identity(pool)
    record = read(pool / 'host.json')
    if record.get('pool_id') != configured['pool_id'] or not same_process(record.get('process')):
        raise RuntimeError('Resident pool stopped; no silent model reload or endpoint rebinding')
    if record.get('status') != 'ready' or set(record.get('services', {})) != {'mm', 'trellis'}:
        raise RuntimeError('Resident pool is not ready: ' + str(record.get('status')))
    if not all(same_process(item) for item in record['services'].values()):
        raise RuntimeError('A resident worker exited; no silent model reload')
    return record


def grant_id(batch):
    return object_hash([str(batch), digest(Path(batch) / 'plan.json')])


def authorize(batch, pool=None):
    pool = POOL if pool is None else Path(pool)
    batch = Path(batch)
    plan = verified_plan(batch)
    host = host_record(pool)
    configured = identity(pool)
    record = dict(version=POLICY, pool_id=configured['pool_id'], pool=str(pool),
        grant_id=grant_id(batch), batch=str(batch), plan_sha256=digest(batch / 'plan.json'),
        run_names=[row['run_name'] for row in plan['cases']], endpoints=host['endpoints'],
        devices=host['devices'], status='authorized', binding=configured['binding'])
    with locked(pool, 'authorization'):
        path = pool / 'grants' / (record['grant_id'] + '.json')
        if path.exists() and read(path) != record:
            raise PermissionError('Existing authorization differs or was revoked; no implicit replacement')
        attached = batch / 'resident_pool_binding.json'
        if attached.exists() and read(attached) != record:
            raise PermissionError('Batch is bound to another pool; no implicit service migration')
        save(path, record)
        save(attached, record)
        save(batch / 'endpoints.json', host['endpoints'])
        save(batch / 'devices.json', host['devices'])
    return record


def bind_run(directory, batch, endpoints, devices, pool=None):
    from serial_resident_v1 import FILES as LEGACY_FILES
    pool = POOL if pool is None else Path(pool)
    directory = Path(directory)
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('attempts') or state.get('transactions') or POLICY in spec or RUN_POLICY in spec:
        raise ValueError('Shared resident binding is for fresh runs only')
    attached = read(Path(batch) / 'resident_pool_binding.json')
    if (attached != read(pool / 'grants' / (attached['grant_id'] + '.json'))
            or attached['status'] != 'authorized' or directory.name not in attached['run_names']
            or attached['pool_id'] != identity(pool)['pool_id']
            or attached['binding'] != identity(pool)['binding'] or attached['pool'] != str(pool)
            or attached['batch'] != str(batch) or attached['grant_id'] != grant_id(batch)
            or digest(Path(batch) / 'plan.json') != attached['plan_sha256']
            or endpoints != attached['endpoints'] or devices != attached['devices']):
        raise PermissionError('Run lacks a matching shared resident authorization')
    spec[RUN_POLICY] = dict(batch=str(batch), plan_sha256=attached['plan_sha256'],
        endpoints=endpoints, devices=devices, model_cache_only=True, independent_inspection=True)
    spec[POLICY] = dict(pool_id=attached['pool_id'], pool=str(pool), grant_id=attached['grant_id'])
    from gpu_solid_v1 import DEVICE_POLICY, freeze_device
    spec[DEVICE_POLICY] = freeze_device(spec[POLICY], spec[RUN_POLICY], host_record(pool))
    state['spec_hash'] = object_hash(spec)
    release['files'].update({str(HERE / name): digest(HERE / name) for name in LEGACY_FILES})
    release['files'].update(attached['binding']['sources'])
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)


def validate_job(job, checksum, role, pool, endpoint):
    from resident_generation_v1 import validate_job as validate_original
    job, pool = Path(job), Path(pool)
    if job.resolve() != job or job.name != 'worker_job.json' or len(job.parents) < 3:
        raise PermissionError('Only canonical controller generation jobs are accepted')
    directory = job.parents[2]
    if directory.parent != HERE / 'runs' or job.parent.parent != directory / 'attempts':
        raise PermissionError('Job is outside the controller attempt layout')
    spec = read(directory / 'spec.json')
    if read(directory / 'state.json').get('spec_hash') != object_hash(spec):
        raise PermissionError('Run specification changed after binding')
    shared = spec.get(POLICY, {})
    batch = Path(spec.get(RUN_POLICY, {}).get('batch', ''))
    if batch.resolve() != batch or not batch.is_relative_to(HERE / 'batches'):
        raise PermissionError('Job batch is outside the project')
    configured = identity(pool)
    expected = dict(pool_id=configured['pool_id'], pool=str(pool), grant_id=grant_id(batch))
    if shared != expected:
        raise PermissionError('Job has no matching shared resident grant')
    grant = read(pool / 'grants' / (shared['grant_id'] + '.json'))
    if (grant.get('status') != 'authorized' or grant.get('pool_id') != configured['pool_id']
            or grant.get('binding') != configured['binding'] or grant.get('batch') != str(batch)
            or grant.get('plan_sha256') != digest(batch / 'plan.json')
            or directory.name not in grant.get('run_names', [])
            or grant.get('endpoints', {}).get(role) != endpoint
            or read(batch / 'resident_pool_binding.json') != grant):
        raise PermissionError('Shared resident grant is revoked, stale or for another role/run')
    from resident_pool_queue_v1 import require_active
    require_active(batch, pool)
    return validate_original(job, checksum, role, batch, endpoint)


def health(batch, pool=None):
    pool = POOL if pool is None else Path(pool)
    host = host_record(pool)
    attached = read(Path(batch) / 'resident_pool_binding.json')
    if attached['pool_id'] != host['pool_id'] or attached['endpoints'] != host['endpoints']:
        raise RuntimeError('Batch resident endpoints changed')
    result = {}
    for role, endpoint in host['endpoints'].items():
        status = read(pool / 'services' / role / 'status.json')
        if status.get('status') == 'busy':
            row = dict(status='ready', busy=True, jobs=status['jobs'], model_loads=status['model_loads'],
                pool_id=host['pool_id'], pid=status['pid'], role=role)
        else:
            row = request(endpoint, dict(operation='health'), timeout=10)
        if (row.get('status') != 'ready' or row.get('pool_id') != host['pool_id']
                or row.get('pid') != host['services'][role]['pid'] or row.get('role') != role):
            raise RuntimeError('Unexpected resident identity or unavailable model: ' + role)
        result[role] = row
    return result


def launch(pool, wait_seconds):
    from unattended_services_v1 import unit_active
    configured = identity(pool)
    unit = 'cvpr-v1-shared-resident-' + object_hash(str(pool))[:16] + '.service'
    if not unit_active(unit):
        subprocess.run(['systemd-run', '--user', '--unit=' + unit,
            '--property=Restart=no', '--property=KillMode=control-group',
            '--property=WorkingDirectory=' + str(HERE),
            '--property=StandardOutput=append:' + str(pool / 'host.log'),
            '--property=StandardError=append:' + str(pool / 'host.log'),
            CPU, '-u', '-B', str(HERE / 'resident_pool_host_v1.py'), '--pool', str(pool),
            '--wait-seconds', str(wait_seconds)], check=True, capture_output=True, text=True, timeout=20)
    save(pool / 'launcher.json', dict(unit=unit, pool_id=configured['pool_id'], launched_at=time.time()))


def ensure(batch, pool=None):
    from unattended_services_v1 import unit_active
    pool = POOL if pool is None else Path(pool)
    batch = Path(batch)
    plan = verified_plan(batch)
    with locked(pool, 'launch'):
        old = legacy_hosts()
        if old:
            raise LegacyResidentMigrationRequired('Legacy batch-bound resident is still alive. '
                'One explicitly authorized idle upgrade is required; no duplicate models or old-plan edits. '
                + ', '.join(item['batch'] for item in old))
        if not (pool / 'identity.json').exists():
            save(pool / 'identity.json', dict(pool_id=uuid.uuid4().hex, root=str(HERE), binding=binding()))
        identity(pool)
        if (pool / 'host.json').exists():
            current = read(pool / 'host.json')
            if not same_process(current.get('process')):
                raise RuntimeError('Previous resident host stopped; explicit recovery is required')
            if current.get('status') not in ('waiting_devices', 'loading'):
                host_record(pool)
        elif not (pool / 'launcher.json').exists():
            launch(pool, plan['execution']['service_wait_seconds'])
        started = time.monotonic()
        while not (pool / 'host.json').exists() or read(pool / 'host.json').get('status') in ('waiting_devices', 'loading'):
            launcher = read(pool / 'launcher.json')
            if not unit_active(launcher['unit']):
                raise RuntimeError('Resident launcher exited; explicit recovery required')
            if time.monotonic() - started > plan['execution']['service_wait_seconds'] + 1800:
                raise TimeoutError('Resident startup pending; no second host will be launched')
            time.sleep(2)
        host_record(pool)
        authorize(batch, pool)
        return health(batch, pool)


def status(pool=None):
    pool = POOL if pool is None else Path(pool)
    return dict(version=POLICY, pool=str(pool),
        host=read(pool / 'host.json') if (pool / 'host.json').exists() else None,
        legacy_hosts=legacy_hosts(),
        queue=[read(path) for path in sorted((pool / 'queue').glob('*.json'))])
