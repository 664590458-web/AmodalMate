import fcntl
import os
from pathlib import Path
import subprocess
import time

from common import HERE, PROJECT, digest, object_hash, read, save
import resident_pool_v1 as pool
from resident_pool_queue_v1 import require_active
from unattended_execution_v1 import same_process


DEVICE_POLICY = 'resident_mm_device_v1'


def device_uuid(index):
    import re
    if not isinstance(index, str) or not index.isdecimal():
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: invalid frozen MM device index')
    observed = subprocess.check_output(['nvidia-smi', '--id=' + index,
        '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=10).strip()
    if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', observed):
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: invalid MM GPU UUID observation')
    return observed


def freeze_device(shared, resident, host):
    index = resident['devices']['mm']
    if host['pool_id'] != shared['pool_id'] or host['devices']['mm'] != index:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: resident assignment changed before freezing')
    return dict(version=DEVICE_POLICY, role='mm', gpu_index=index, gpu_uuid=device_uuid(index),
        pool_id=shared['pool_id'], pool=shared['pool'], grant_id=shared['grant_id'])


def device_binding(run):
    import re
    if run is None:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: explicit frozen MM device binding required')
    spec = read(Path(run) / 'spec.json')
    if read(Path(run) / 'state.json')['spec_hash'] != object_hash(spec):
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: run specification changed')
    record = spec.get(DEVICE_POLICY)
    expected_fields = {'version', 'role', 'gpu_index', 'gpu_uuid', 'pool_id', 'pool', 'grant_id'}
    if (not isinstance(record, dict) or set(record) != expected_fields
            or record.get('version') != DEVICE_POLICY or record.get('role') != 'mm'
            or not isinstance(record.get('gpu_index'), str) or not record['gpu_index'].isdecimal()
            or not isinstance(record.get('gpu_uuid'), str)
            or not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', record['gpu_uuid'])):
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: missing or invalid frozen MM device binding')
    shared = spec.get(pool.POLICY, {})
    resident = spec.get(pool.RUN_POLICY, {})
    if (any(record[key] != shared.get(key) for key in ('pool_id', 'pool', 'grant_id'))
            or record['gpu_index'] != resident.get('devices', {}).get('mm')):
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: device binding differs from authorized resident assignment')
    return dict(record)

FILES = ('gpu_solid_v1.py', 'gpu_solid_worker_v1.py', 'gpu_solid_core_v1.py')


class SolidGPUResourceUnavailable(RuntimeError):
    pass


def binding(run=None):
    return dict(version='gpu_parity_solid_v1', sources={name: digest(HERE / name) for name in FILES},
        gpu_uuid=device_binding(run)['gpu_uuid'] if run is not None else None, pitch_native=1 / 1024, slab_rows=8, torch_memory_fraction=.25,
        minimum_free_mib=20480, launch_free_mib=32768, process_memory_mib=24576,
        maximum_utilization_at_launch=10, timeout_seconds=600, cpu_threads=4,
        active_cell_limit=24000000, ray_backend='original_cpu_embree',
        shared_resident_role='mm', serialized_pool_compute=True, resident_cache_retained=True,
        geometry_rules_changed=False, automatic_acceptance=False)


def gpu_status(run=None):
    gpu_uuid = device_binding(run)['gpu_uuid']
    try:
        result = subprocess.run(['nvidia-smi', '--id=' + gpu_uuid,
            '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
            text=True, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: device query unavailable; no geometry assessed') from error
    if result.returncode:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: bound GPU unavailable; no geometry assessed')
    try:
        free, utilization = [int(value.strip()) for value in result.stdout.strip().split(',')]
    except ValueError as error:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: invalid device observation; no geometry assessed') from error
    return dict(free_mib=free, utilization_percent=utilization, at=time.time())


def available(status, policy):
    return status['free_mib'] >= policy['launch_free_mib'] and status['utilization_percent'] <= policy['maximum_utilization_at_launch']


def shared_mm_status(run, require_lease=False):
    try:
        return _shared_mm_status(run, require_lease)
    except SolidGPUResourceUnavailable:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: shared MM readiness check failed: ' +
            type(error).__name__ + ': ' + str(error)[:500]) from error


def _shared_mm_status(run, require_lease=False):
    spec = read(Path(run) / 'spec.json')
    expected = device_binding(run)
    host = pool.host_record()
    shared = spec.get(pool.POLICY, {})
    if shared.get('pool_id') != host['pool_id'] or shared.get('pool') != str(pool.POOL):
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: run is not bound to the current resident pool')
    batch = Path(spec[pool.RUN_POLICY]['batch'])
    if require_lease:
        require_active(batch)
    if host['devices']['mm'] != expected['gpu_index']:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: MM device index differs from frozen resident assignment')
    observed_uuid = device_uuid(expected['gpu_index'])
    if observed_uuid != expected['gpu_uuid']:
        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: MM GPU identity differs from the frozen shared device')
    status = read(pool.POOL / 'services/mm/status.json')
    ready = (status.get('status') == 'ready' and status.get('pid') == host['services']['mm']['pid']
        and status.get('pool_id') == host['pool_id'] and same_process(status.get('process')))
    return dict(ready=ready, pid=status.get('pid'), model_loads=status.get('model_loads'),
        resident_status=status.get('status'), gpu_uuid=observed_uuid, resident_models_reloaded=False)


def ensure_lock():
    path = HERE / 'resident_pool_v1/solid_gpu.lock'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a+'):
            pass
    return path


def validate_job(path):
    path = Path(path)
    job = read(path)
    root, run = Path(job['root']), Path(job['run'])
    if path != path.resolve() or root != root.resolve() or run != run.resolve():
        raise PermissionError('Canonical GPU solid paths required')
    spec = read(run / 'spec.json')
    if (run.parent != HERE / 'runs' or root.parent.parent.parent.parent.parent != run
            or root.parent.name != 'cases' or root.parent.parent.name != 'workspace'
            or root.name != spec['case_id'] or root.relative_to(run).parts[0] != 'attempts'
            or path != root / 'outputs/solid_repair_v2/gpu_job.json'):
        raise PermissionError('GPU solid worker is restricted to its exact attempt workspace')
    release = read(run / 'release.json')
    if read(run / 'state.json')['spec_hash'] != object_hash(spec):
        raise ValueError('Run specification is not frozen')
    for name, checksum in binding(run)['sources'].items():
        if (release['files'].get(str(HERE / name)) != checksum
                or spec.get('stability_reliability_v1', {}).get('sources', {}).get(name) != checksum):
            raise ValueError('GPU solid implementation is not in the authorized release')
    if (job['policy'] != binding(run) or job['spec_sha256'] != digest(run / 'spec.json')
            or job['release_sha256'] != digest(run / 'release.json')):
        raise ValueError('GPU solid frozen runtime changed')
    source = root / 'outputs/official_geometry_standard/G4/raw.npz'
    scale = root / 'outputs/scale_then_axis_v1/observation/scale_only.json'
    if (source != source.resolve() or scale != scale.resolve() or digest(source) != job['source_sha256']
            or digest(scale) != job['scale_sha256']):
        raise ValueError('GPU solid input binding changed')
    attempt_job = root.parent.parent.parent / 'worker_job.json'
    original = read(attempt_job)
    if original.get('stage') != 'solid' or original.get('phase') != 'execute' or original.get('operation') != 'default':
        raise PermissionError('GPU solid is only the original default solid executor')
    return job


def prepare_voxels(root):
    root = Path(root).resolve()
    run = root.parent.parent.parent.parent.parent
    source = root / 'outputs/official_geometry_standard/G4/raw.npz'
    scale = root / 'outputs/scale_then_axis_v1/observation/scale_only.json'
    output = root / 'outputs/solid_repair_v2'
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('raw.npz', 'filled_voxels.npz', 'gpu_job.json')):
        raise ValueError('Fresh solid attempt required; no implicit reuse or replay')
    policy = binding(run)
    lock_path = ensure_lock()
    with lock_path.open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: another solid worker holds the GPU lease') from error
        status = gpu_status(run)
        resident = shared_mm_status(run, require_lease=True)
        if not available(status, policy) or not resident['ready']:
            save(output / 'gpu_resource.json', dict(status='unavailable', observed=status, resident=resident, policy=policy,
                geometry_accepted=False, no_worker_started=True))
            raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: insufficient idle GPU capacity; preserve geometry and retry only after resources change')
        job = dict(root=str(root), run=str(run), policy=policy,
            spec_sha256=digest(run / 'spec.json'), release_sha256=digest(run / 'release.json'),
            source_sha256=digest(source), scale_sha256=digest(scale))
        path = output / 'gpu_job.json'
        save(path, job)
        validate_job(path)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=policy['gpu_uuid'], PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
        environment.pop('AMODAL_MATE_API_KEY', None)
        for variable, folder in [('MPLCONFIGDIR', 'matplotlib'), ('NUMBA_CACHE_DIR', 'numba'),
                ('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'xdg'), ('TORCH_EXTENSIONS_DIR', 'torch_extensions'),
                ('CUDA_CACHE_PATH', 'cuda'), ('TRITON_CACHE_DIR', 'triton'), ('TORCH_HOME', 'torch'), ('HF_HOME', 'hf')]:
            cache = output / 'cache' / folder
            cache.mkdir(parents=True, exist_ok=True)
            environment[variable] = str(cache)
        command = [environment['AMODAL_MATE_TRELLIS_PYTHON'], '-u', '-B', str(HERE / 'gpu_solid_worker_v1.py'), '--job', str(path)]
        samples, reason = [], None
        started = time.monotonic()
        with (output / 'gpu_worker.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=PROJECT)
            try:
                while process.poll() is None:
                    sample = gpu_status(run)
                    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                        '--format=csv,noheader,nounits'], text=True, timeout=10)
                    used = 0
                    for line in processes.splitlines():
                        fields = [value.strip() for value in line.split(',')]
                        if fields[0] == policy['gpu_uuid'] and int(fields[1]) == process.pid:
                            used = int(fields[2])
                    sample['worker_mib'] = used
                    sample['mm_resident'] = shared_mm_status(run, require_lease=True)
                    samples.append(sample)
                    if not sample['mm_resident']['ready']:
                        reason = 'MM resident became busy or unavailable; stop only the solid worker'
                    elif sample['free_mib'] < policy['minimum_free_mib'] or used > policy['process_memory_mib']:
                        reason = 'GPU memory reserve or worker limit reached'
                    elif time.monotonic() - started > policy['timeout_seconds']:
                        reason = 'GPU worker timeout'
                    if reason:
                        process.terminate()
                        break
                    time.sleep(1)
                try:
                    code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                save(output / 'gpu_resource.json', dict(policy=policy, initial=status, initial_resident=resident, samples=samples,
                    exit_code=process.returncode, stop_reason=reason, seconds=time.monotonic() - started,
                    resident_models_reloaded=False, geometry_accepted=False))
        if reason:
            raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: ' + reason)
        if code:
            failure = read(output / 'gpu_failure.json') if (output / 'gpu_failure.json').exists() else {}
            raise RuntimeError('GPU solid worker incomplete: ' + str(failure))
        if digest(source) != job['source_sha256'] or digest(scale) != job['scale_sha256']:
            raise ValueError('Input changed during GPU solidification')
        return read(output / 'voxelization.json')
