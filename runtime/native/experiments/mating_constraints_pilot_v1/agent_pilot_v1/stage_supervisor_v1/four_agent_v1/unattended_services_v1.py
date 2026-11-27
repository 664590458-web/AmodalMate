import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time

from common import CPU, HERE, object_hash, read, save
from resident_protocol_v1 import request
from unattended_execution_v1 import process_identity, same_process, terminate_owned


def health(batch):
    batch = Path(batch)
    host = read(batch / 'resident_host.json')
    if not same_process(host.get('process')) or host.get('status') != 'ready':
        raise RuntimeError('Resident host is not ready; no silent reload')
    endpoints = read(batch / 'endpoints.json')
    result = {role: request(endpoint, dict(operation='health'), timeout=10) for role, endpoint in endpoints.items()}
    if set(result) != {'mm', 'trellis'} or any(row.get('status') != 'ready' for row in result.values()):
        raise RuntimeError('Both resident roles must be healthy')
    return result


def unit_active(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '--property=ActiveState', '--value'],
        capture_output=True, text=True, timeout=10, check=True)
    return result.stdout.strip() in ('active', 'activating', 'reloading')


def launch_host(batch):
    unit = 'cvpr-v1-resident-' + object_hash(str(batch))[:16] + '.service'
    if not unit_active(unit):
        subprocess.run(['systemd-run', '--user', '--unit=' + unit,
            '--property=Restart=no', '--property=KillMode=control-group',
            '--property=WorkingDirectory=' + str(HERE),
            '--property=StandardOutput=append:' + str(batch / 'resident_host.log'),
            '--property=StandardError=append:' + str(batch / 'resident_host.log'),
            CPU, '-u', '-B', str(HERE / 'ops/unattended_v1.py'), 'host', '--batch', str(batch), '--send'],
            check=True, capture_output=True, text=True, timeout=20)
    record = dict(unit=unit, launched_at=time.time(), independent_service=True)
    save(batch / 'resident_launcher.json', record)
    return record


def host(batch):
    from ops.serial_batch_v1 import gpu_inventory, reserve_pair, idle_devices, PYTHONS
    from unattended_scheduler_v1 import verify_plan
    batch = Path(batch)
    plan = verify_plan(batch)
    with (batch / 'resident_host.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = process_identity(os.getpid())
        record = dict(status='waiting_devices', process=identity, started_at=time.time(), models_reloaded=False)
        save(batch / 'resident_host.json', record)
        held, services, streams = [], [], []
        started = time.monotonic()
        try:
            while not held:
                held = reserve_pair(gpu_inventory(), HERE / 'cache/gpu_reservations')
                if held:
                    idle = {row['uuid'] for row in idle_devices(gpu_inventory())}
                    if not all(row['uuid'] in idle for row, stream in held):
                        for row, stream in held:
                            stream.close()
                        held = []
                if not held:
                    if time.monotonic() - started >= plan['execution']['service_wait_seconds']:
                        raise TimeoutError('No idle GPU pair; no existing resident model was stopped')
                    time.sleep(5)
            devices = {role: row['index'] for role, (row, stream) in zip(('mm', 'trellis'), held)}
            socket_directory = tempfile.mkdtemp(prefix='cvpr-v1-host-')
            endpoints = {role: str(Path(socket_directory) / (role + '.sock')) for role in devices}
            save(batch / 'devices.json', devices)
            save(batch / 'endpoints.json', endpoints)
            record.update(status='loading', devices=devices, endpoints=endpoints)
            save(batch / 'resident_host.json', record)
            for role, device in devices.items():
                directory = batch / 'services' / role
                directory.mkdir(parents=True, exist_ok=True)
                stream = (directory / 'host.log').open('a')
                streams.append(stream)
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONDONTWRITEBYTECODE='1',
                    OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
                services.append(subprocess.Popen([PYTHONS[role], '-u', '-B', str(HERE / 'resident_generation_v1.py'),
                    '--role', role, '--batch', str(batch), '--endpoint', endpoints[role], '--parent-pid', str(os.getpid())],
                    cwd=HERE, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True))
            record['services'] = {role: process_identity(process.pid) for role, process in zip(devices, services)}
            save(batch / 'resident_host.json', record)
            warmup = time.monotonic()
            while not all(Path(endpoint).exists() for endpoint in endpoints.values()):
                if any(process.poll() is not None for process in services) or time.monotonic() - warmup > 1800:
                    raise RuntimeError('Resident warmup failed; models are not automatically reloaded')
                time.sleep(2)
            record.update(status='ready', ready_at=time.time())
            save(batch / 'resident_host.json', record)
            while not (batch / 'resident_stop.json').exists():
                if any(process.poll() is not None for process in services):
                    record.update(status='degraded', reason='A resident exited; no automatic regeneration or reload')
                record['heartbeat_at'] = time.time()
                save(batch / 'resident_host.json', record)
                time.sleep(5)
        except Exception as error:
            record.update(status='failed', reason=str(error)[:1200])
            save(batch / 'resident_host.json', record)
            raise
        finally:
            for process in services:
                terminate_owned(process)
            for stream in streams:
                stream.close()
            for row, stream in held:
                stream.close()
            record.update(status='stopped', stopped_at=time.time())
            save(batch / 'resident_host.json', record)


def ensure(batch):
    from unattended_scheduler_v1 import verify_plan
    batch = Path(batch)
    plan = verify_plan(batch)
    with (batch / 'resident_launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        host_path = batch / 'resident_host.json'
        launcher_path = batch / 'resident_launcher.json'
        record = read(host_path) if host_path.exists() else read(launcher_path) if launcher_path.exists() else None
        live = record is not None and (same_process(record.get('process')) if 'process' in record
            else unit_active(record['unit']))
        if record is not None and not live:
            raise RuntimeError('Previous host stopped; explicit service recovery is required, not silent reload')
        if record is None:
            launch_host(batch)
        started = time.monotonic()
        while time.monotonic() - started < plan['execution']['service_wait_seconds'] + 1800:
            if host_path.exists():
                record = read(host_path)
                if record['status'] == 'ready':
                    return health(batch)
                if record['status'] in ('failed', 'stopped', 'degraded'):
                    raise RuntimeError('Resident host is unavailable: ' + record.get('reason', record['status']))
            if launcher_path.exists() and not unit_active(read(launcher_path)['unit']):
                raise RuntimeError('Resident launcher exited')
            time.sleep(2)
        raise TimeoutError('Resident startup still pending; do not launch a second host')
