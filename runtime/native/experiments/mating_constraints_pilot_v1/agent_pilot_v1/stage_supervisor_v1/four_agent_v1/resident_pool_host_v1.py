import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time

from common import HERE, digest, read, save
from unattended_execution_v1 import process_identity, terminate_owned
import resident_pool_v1 as pool_api


def requested_devices(pool, configured):
    path = Path(pool) / 'device_request.json'
    expected = configured.get('device_request_sha256')
    if not path.exists() and expected is None:
        return None
    if not path.is_file() or expected != digest(path):
        raise PermissionError('Explicit GPU request is missing or changed')
    request = read(path)
    if (request.get('shared_use_authorized') is not True
            or not isinstance(request.get('user_statement'), str)
            or not request['user_statement'].strip()
            or set(request.get('devices', {})) != {'mm', 'trellis'}):
        raise PermissionError('Explicit shared GPU assignment requires user authorization')
    selected = list(request['devices'].values())
    for device in selected:
        if (not isinstance(device, dict) or not isinstance(device.get('index'), str)
                or not device['index'].isdigit() or not isinstance(device.get('uuid'), str)
                or not device['uuid'].startswith('GPU-')
                or type(device.get('minimum_free_mib')) is not int or device['minimum_free_mib'] <= 0):
            raise ValueError('Each requested GPU needs an index, UUID and positive free-memory minimum')
    if len({device['uuid'] for device in selected}) != 2 or len({device['index'] for device in selected}) != 2:
        raise ValueError('MM and TRELLIS require separate requested GPUs')
    return request


def requested_rows(rows, request):
    selected = []
    for role in ('mm', 'trellis'):
        wanted = request['devices'][role]
        matches = [row for row in rows if row['index'] == wanted['index'] and row['uuid'] == wanted['uuid']]
        if len(matches) != 1 or matches[0]['total'] - matches[0]['used'] < wanted['minimum_free_mib']:
            return []
        selected.append(matches[0])
    return selected


def reserve_requested(rows, lock_directory, request):
    selected = requested_rows(rows, request)
    if not selected:
        return []
    return lock_rows(selected, lock_directory)


def lock_rows(selected, lock_directory):
    lock_directory = Path(lock_directory)
    lock_directory.mkdir(parents=True, exist_ok=True)
    acquired = []
    try:
        for row in selected:
            stream = (lock_directory / (row['uuid'] + '.lock')).open('a')
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                for previous, handle in acquired:
                    handle.close()
                return []
            except BaseException:
                stream.close()
                raise
            acquired.append((row, stream))
        return acquired
    except BaseException:
        for row, stream in acquired:
            stream.close()
        raise


def selected_idle_rows(idle, devices):
    by_index = {row['index']: row for row in idle}
    indices = sorted(set(devices.values()))
    return [by_index[i] for i in indices] if all(i in by_index for i in indices) else []


def host(pool, wait_seconds=600):
    from ops.serial_batch_v1 import gpu_inventory, reserve_pair, idle_devices, PYTHONS
    pool = Path(pool)
    configured = pool_api.identity(pool)
    reader_devices = configured['binding'].get('reader_devices')
    device_request = requested_devices(pool, configured)
    if reader_devices is not None and device_request is not None:
        raise ValueError('Conflicting GPU assignments')
    with (pool / 'host.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (pool / 'host.json').exists():
            raise RuntimeError('Existing pool instance is not silently restarted')
        if pool_api.legacy_hosts():
            raise pool_api.LegacyResidentMigrationRequired('Legacy resident is still alive; no duplicate model pair')
        record = dict(status='waiting_devices', pool_id=configured['pool_id'],
            process=process_identity(os.getpid()), started_at=time.time(), batch_independent=True)
        if device_request:
            record.update(device_request_sha256=configured['device_request_sha256'],
                shared_devices=True, device_request=device_request)
        save(pool / 'host.json', record)
        held, workers, streams = [], [], []
        try:
            started = time.monotonic()
            while not held:
                inventory = gpu_inventory()
                locks = HERE / 'cache/gpu_reservations'
                if reader_devices is not None:
                    rows = selected_idle_rows(idle_devices(inventory), reader_devices)
                    held = lock_rows(rows, locks) if rows else []
                else:
                    held = (reserve_requested(inventory, locks, device_request)
                            if device_request else reserve_pair(inventory, locks))
                if held:
                    refreshed = gpu_inventory()
                    idle = {row['uuid'] for row in (requested_rows(refreshed, device_request)
                        if device_request else idle_devices(refreshed))}
                    if not all(row['uuid'] in idle for row, stream in held):
                        for row, stream in held:
                            stream.close()
                        held = []
                if not held:
                    if time.monotonic() - started >= wait_seconds:
                        raise TimeoutError('Requested GPU resources unavailable; no existing model or unrelated process was stopped')
                    time.sleep(5)
            devices = reader_devices or {role: row['index'] for role, (row, stream) in zip(('mm', 'trellis'), held)}
            socket_directory = tempfile.mkdtemp(prefix='cvpr-shared-')
            endpoints = {role: str(Path(socket_directory) / (role + '.sock')) for role in devices}
            record.update(status='loading', devices=devices, endpoints=endpoints)
            save(pool / 'host.json', record)
            for role, device in devices.items():
                directory = pool / 'services' / role
                directory.mkdir(parents=True, exist_ok=True)
                stream = (directory / 'host.log').open('a')
                streams.append(stream)
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONDONTWRITEBYTECODE='1',
                    OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
                environment.pop('AMODAL_MATE_API_KEY', None)
                if not PYTHONS[role]:
                    raise ValueError('Set the configured interpreter for ' + role)
                workers.append(subprocess.Popen([PYTHONS[role], '-u', '-B', str(HERE / 'resident_pool_worker_v1.py'),
                    '--role', role, '--pool', str(pool), '--endpoint', endpoints[role], '--parent-pid', str(os.getpid())],
                    cwd=HERE, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True))
            record['services'] = {role: process_identity(process.pid) for role, process in zip(devices, workers)}
            save(pool / 'host.json', record)
            started = time.monotonic()
            while not all(Path(endpoint).exists() for endpoint in endpoints.values()):
                if any(process.poll() is not None for process in workers) or time.monotonic() - started > 1800:
                    raise RuntimeError('Resident warmup failed; no automatic model reload')
                time.sleep(2)
            record.update(status='ready', ready_at=time.time())
            save(pool / 'host.json', record)
            while not (pool / 'stop.json').exists():
                if any(process.poll() is not None for process in workers):
                    record.update(status='degraded', reason='Resident exited; healthy model remains loaded')
                record['heartbeat_at'] = time.time()
                save(pool / 'host.json', record)
                time.sleep(5)
        except Exception as error:
            record.update(status='failed', reason=str(error)[:1200])
            save(pool / 'host.json', record)
            raise
        finally:
            for worker in workers:
                terminate_owned(worker)
            for stream in streams:
                stream.close()
            for row, stream in held:
                stream.close()
            record.update(status='stopped', stopped_at=time.time())
            save(pool / 'host.json', record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=int, default=600)
    args = parser.parse_args()
    if args.pool.resolve() != pool_api.POOL or args.wait_seconds <= 0:
        parser.error('Use the configured project-local shared pool')
    return host(args.pool, args.wait_seconds)


if __name__ == '__main__':
    main()
