from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .storage import digest, read, save

POLICY = 'solid_workload_guard_v1'


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        worker_sha256=digest(Path(__file__).with_name('solid_workload_worker.py')))


def enabled(spec):
    value = spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Solid workload guard requires its exact frozen binding')
    return True


def observe(job, stats, mesh_scale=None):
    root = Path(job['root'])
    limit = job['policy']['active_cell_limit']
    exceeded = stats['active_cells'] > limit
    resource = root / 'outputs/solid_repair_v2/gpu_resource.json'
    record = dict(category='workload_exceeded' if exceeded else 'within_workload',
        scope='case', retryable=False, geometry_verdict='not_established',
        measured=stats, mesh_scale=mesh_scale,
        limits=dict(active_cells=limit, pitch_native=job['policy']['pitch_native']),
        source_sha256=job['source_sha256'], spec_sha256=job['spec_sha256'],
        gpu_uuid=job['policy']['gpu_uuid'], resource_observation=read(resource) if resource.exists() else None,
        no_automatic_retry=True, policy=binding())
    save(root / 'outputs/solid_repair_v2/workload.json', record)
    return record


def enrich_failure(state, root, receipt):
    if not enabled(state.spec) or receipt.get('checks', {}).get('worker_completed') is not False:
        return
    root = Path(root)
    from . import solid_capacity
    admission = root / 'outputs/solid_repair_v2/capacity_admission.json'
    if solid_capacity.enabled(state.spec) and admission.exists():
        if admission.is_symlink() or admission.resolve() != admission:
            raise ValueError('Invalid solid capacity admission path')
        capacity = read(admission)
        if (capacity['policy'] != solid_capacity.binding()
                or capacity['spec_sha256'] != digest(state.directory / 'spec.json')
                or capacity['source_sha256'] != digest(root / 'outputs/official_geometry_standard/G4/raw.npz')):
            raise ValueError('Solid capacity admission source/version changed')
        if capacity['passed'] is False:
            receipt['evidence'].update(category='worker_execution', capacity_admission=capacity,
                geometry_verdict='not_established')
            return
    path = root / 'outputs/solid_repair_v2/workload.json'
    if not path.exists():
        return
    if path.is_symlink() or path.resolve() != path:
        raise ValueError('Invalid workload receipt path')
    report = read(path)
    if (report['policy'] != binding() or report['spec_sha256'] != digest(state.directory / 'spec.json')
            or report['source_sha256'] != digest(root / 'outputs/official_geometry_standard/G4/raw.npz')):
        raise ValueError('Workload observation source/version changed')
    resource = root / 'outputs/solid_repair_v2/gpu_resource.json'
    observed = read(resource) if resource.exists() else None
    if observed and observed.get('stop_reason'):
        return
    if report['category'] == 'workload_exceeded':
        receipt['evidence'].update(category='workload_exceeded', workload=report,
            resource_observation=observed, geometry_verdict='not_established')


@contextmanager
def scope(spec):
    from . import solid_capacity
    if not enabled(spec):
        if solid_capacity.enabled(spec):
            raise ValueError('Expanded solid capacity requires workload observation')
        yield
        return
    import gpu_solid_v1 as native
    original = native.subprocess

    class ProcessProxy:
        def __getattr__(self, name):
            return getattr(original, name)

        def Popen(self, command, **kwargs):
            command = list(command)
            delegate = str(native.HERE / 'gpu_solid_worker_v1.py')
            if delegate in command:
                position = command.index(delegate)
                command[position] = str(Path(__file__).with_name('solid_workload_worker.py'))
                command.extend(['--delegate', delegate])
            return original.Popen(command, **kwargs)

    with solid_capacity.scope(spec), patch.object(native, 'subprocess', ProcessProxy()):
        yield
