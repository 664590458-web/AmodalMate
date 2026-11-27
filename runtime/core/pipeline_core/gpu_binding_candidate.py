from pathlib import Path

from .storage import digest


EXPECTED = {
    'gpu_solid_v1.py': '04ec0854db67261cdd22006c854e97f41d751c5b2f052ab704eba84153ef4a5c',
    'gpu_solid_worker_v1.py': '467955a10dab9eb837252e72e40693124486d89617f334a4ec8b89f7d755b652',
    'resident_pool_v1.py': 'ffb920e0647eeb73d1bc2044bf98bb1f3217d5f775caf5ab778f54ad346ffd51',
    'workflow_resources_v1.py': '39f30448e7163c53c1701e78e07097dd0058071b00dd551253a484bc510fe207',
}

DEVICE_FUNCTIONS = '''DEVICE_POLICY = 'resident_mm_device_v1'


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
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unsupported GPU binding source span: ' + old[:90])
    return text.replace(old, new)


def patch_sources(root):
    root = Path(root)
    if any(digest(root / name) != checksum for name, checksum in EXPECTED.items()):
        raise ValueError('GPU binding patch requires exact reviewed native sources')
    source = (root / 'gpu_solid_v1.py').read_text()
    source = replace_once(source, "GPU_UUID = 'GPU-34c34dd4-f428-98e8-b8e3-8eb2ec9301e7'", DEVICE_FUNCTIONS)
    source = replace_once(source, 'def binding():', 'def binding(run=None):')
    source = replace_once(source, 'gpu_uuid=GPU_UUID,', "gpu_uuid=device_binding(run)['gpu_uuid'] if run is not None else None,")
    source = replace_once(source, 'def gpu_status():', "def gpu_status(run=None):\n    gpu_uuid = device_binding(run)['gpu_uuid']")
    source = replace_once(source, "'--id=' + GPU_UUID", "'--id=' + gpu_uuid")
    source = replace_once(source, "    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:\n        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: shared MM readiness cannot be verified') from error",
        "    except SolidGPUResourceUnavailable:\n        raise\n    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:\n        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: shared MM readiness check failed: ' +\n            type(error).__name__ + ': ' + str(error)[:500]) from error")
    source = replace_once(source, '    host = pool.host_record()', '    expected = device_binding(run)\n    host = pool.host_record()')
    source = replace_once(source, "    observed_uuid = subprocess.check_output(['nvidia-smi', '--id=' + str(host['devices']['mm']),\n        '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=10).strip()\n    if observed_uuid != GPU_UUID:",
        "    if host['devices']['mm'] != expected['gpu_index']:\n        raise SolidGPUResourceUnavailable('SOLID_GPU_RESOURCE: MM device index differs from frozen resident assignment')\n    observed_uuid = device_uuid(expected['gpu_index'])\n    if observed_uuid != expected['gpu_uuid']:")
    source = source.replace("binding()['sources']", "binding(run)['sources']")
    source = source.replace("job['policy'] != binding()", "job['policy'] != binding(run)")
    source = replace_once(source, '    policy = binding()', '    policy = binding(run)')
    source = source.replace('gpu_status()', 'gpu_status(run)')
    source = source.replace('CUDA_VISIBLE_DEVICES=GPU_UUID', "CUDA_VISIBLE_DEVICES=policy['gpu_uuid']")
    source = source.replace('fields[0] == GPU_UUID', "fields[0] == policy['gpu_uuid']")
    if 'GPU_UUID' in source:
        raise ValueError('Fixed GPU identity survived native patch')
    (root / 'gpu_solid_v1.py').write_text(source)
    worker = (root / 'gpu_solid_worker_v1.py').read_text()
    worker = replace_once(worker, 'from gpu_solid_v1 import GPU_UUID, validate_job', 'from gpu_solid_v1 import validate_job')
    worker = replace_once(worker, "        assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU_UUID",
        "        if os.environ.get('CUDA_VISIBLE_DEVICES') != job['policy']['gpu_uuid']:\n            raise PermissionError('GPU solid worker device differs from frozen job')")
    worker = replace_once(worker, 'gpu_uuid=GPU_UUID,', "gpu_uuid=job['policy']['gpu_uuid'],")
    (root / 'gpu_solid_worker_v1.py').write_text(worker)
    resident = (root / 'resident_pool_v1.py').read_text()
    resident = replace_once(resident,
        "    spec[POLICY] = dict(pool_id=attached['pool_id'], pool=str(pool), grant_id=attached['grant_id'])\n    state['spec_hash'] = object_hash(spec)",
        "    spec[POLICY] = dict(pool_id=attached['pool_id'], pool=str(pool), grant_id=attached['grant_id'])\n    from gpu_solid_v1 import DEVICE_POLICY, freeze_device\n    spec[DEVICE_POLICY] = freeze_device(spec[POLICY], spec[RUN_POLICY], host_record(pool))\n    state['spec_hash'] = object_hash(spec)")
    (root / 'resident_pool_v1.py').write_text(resident)
    resource = (root / 'workflow_resources_v1.py').read_text()
    resource = replace_once(resource, 'shares the MM GPU1 device', 'shares the frozen run-bound MM device')
    resource = replace_once(resource, '    try:\n        policy = solid.binding()\n        gpu = solid.gpu_status()',
        '    policy = None\n    try:\n        policy = solid.binding(directory)\n        gpu = solid.gpu_status(directory)')
    resource = replace_once(resource, 'gpu_uuid=solid.GPU_UUID, geometry_accepted=False)',
        "gpu_uuid=policy['gpu_uuid'] if policy else None, error_type=type(error).__name__, geometry_accepted=False)")
    (root / 'workflow_resources_v1.py').write_text(resource)
    return {name: dict(before=checksum, after=digest(root / name)) for name, checksum in EXPECTED.items()}
