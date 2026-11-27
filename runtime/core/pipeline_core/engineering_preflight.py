import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .engineering import block, enabled
from .storage import digest, read, save


PROBE = '''import importlib.util, json, pathlib, sys
root, source = map(pathlib.Path, sys.argv[1:])
import numpy as np
sys.path[:0] = [str(source), str(source.parent)]
import cleanup_proxy_v1 as proxy
spec = importlib.util.spec_from_file_location('engineering_native_worker', source.parent / 'worker.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
common = worker.setup(root, False)
common.isolate_prediction(block_b=True)
import torch, cumesh, trimesh, queue
assert 'pipeline_core' not in pathlib.Path(queue.__file__).parts, 'Project module shadowed stdlib queue'
raw = root / 'outputs/G4/raw.npz'
values = np.load(raw)
assert values['vertices'].shape == (4, 3) and values['faces'].shape == (4, 3)
common.save_json(root / 'worker_result.json', dict(completed=True, preflight_only=True))
common.save_json(root / 'failure.json', dict(preflight_write_probe=True))
cleanup = proxy.ensure(root, None, newly_cleaned_default=True)
assert cleanup['reused'] is False and proxy.valid(root)
assert proxy.ensure(root, None)['reused'] is True
assert cleanup['implementation_sha256'] == proxy.IMPLEMENTATION_SHA256
blocked = []
for path in [root / 'inputs/B_full.ply', root / 'scoring_only/gt.json',
             root.parent / 'case_other/private.json',
             source.parents[4].parents[1] / 'data/forbidden.json',
             source / 'cleanup_proxy_v1.py', source / 'runs/other/state.json']:
    try:
        path.read_bytes()
    except PermissionError:
        blocked.append(str(path))
    else:
        raise AssertionError('Isolation probe did not deny ' + str(path))
common.save_json(root / 'probe_receipt.json', dict(passed=True, blocked=blocked,
    stdlib_queue_source=queue.__file__,
    cleanup_finalization_verified=True, proxy_reuse_verified=True,
    implementation_sha256=cleanup['implementation_sha256'],
    dependencies={name: dict(version=str(getattr(module, '__version__', 'unreported')), source=module.__file__)
        for name, module in [('numpy', np), ('torch', torch), ('cumesh', cumesh), ('trimesh', trimesh)]},
    scope='Native isolation, raw NPZ read, atomic receipts and real cleanup proxy finalization on synthetic tetrahedron; no GPU execution'))
'''


def wrapped_probe(directory, source_root, job, checksum):
    directory, source_root, job = Path(directory), Path(source_root), Path(job)
    if (job.is_symlink() or job != job.resolve() or not job.is_relative_to(directory / 'attempts')
            or not job.parent.name.startswith('_engineering_probe_') or digest(job) != checksum):
        raise PermissionError('Invalid managed preflight job')
    spec = read(directory / 'spec.json')
    root = job.parent / 'workspace/cases' / spec['case_id']
    if read(job) != dict(root=str(root)) or root != root.resolve():
        raise PermissionError('Preflight workspace differs from its bound run')
    previous = sys.argv
    try:
        sys.argv = ['managed_preflight', str(root), str(source_root)]
        exec(compile(PROBE, '<managed_native_preflight>', 'exec'), {'__name__': '__managed_preflight__'})
    finally:
        sys.argv = previous


def probe(directory, source_root, interpreter):
    directory, source_root = Path(directory), Path(source_root)
    if not directory.resolve().is_relative_to(source_root.resolve() / 'runs'):
        raise ValueError('Native preflight must use a scratch or actual run inside its source root')
    spec = read(directory / 'spec.json')
    attempts = directory / 'attempts'
    attempts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='_engineering_probe_', dir=attempts) as temporary:
        attempt = Path(temporary)
        root = attempt / 'workspace/cases' / spec['case_id']
        (root / 'outputs/G4').mkdir(parents=True)
        import numpy as np
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        np.savez(root / 'outputs/G4/raw.npz', vertices=vertices, faces=faces)
        cleanup = root / 'outputs/official_geometry_standard/G4'
        cleanup.mkdir(parents=True)
        for filename in ('raw.npz', 'fit_proxy.npz'):
            np.savez(cleanup / filename, vertices=vertices, faces=faces)
        save(attempt / 'worker_job.json', dict(root=str(root), stage='cleanup', operation='default'))
        sandbox = ['bwrap', '--die-with-parent', '--unshare-net', '--ro-bind', '/', '/',
            '--bind', str(root), str(root), '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
        managed = (directory / 'core_runtime/binding.json').is_file()
        if managed:
            from .binding import verify_runtime_binding
            binding = verify_runtime_binding(directory, source_root)
            wrapper = Path(binding['release_root']) / 'pipeline_core/numeric_worker.py'
            job = attempt / 'preflight_job.json'
            save(job, dict(root=str(root)))
            command = sandbox + [str(interpreter), '-B', str(wrapper), '--run', str(directory),
                '--delegate', str(source_root / 'stage_worker.py'), '--preflight-job', str(job),
                '--job-sha256', digest(job)]
        else:
            command = sandbox + [str(interpreter), '-B', '-c', PROBE, str(root), str(source_root)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120,
            env=dict({k: v for k, v in os.environ.items() if k != 'AMODAL_MATE_API_KEY'}, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))
        if result.returncode:
            raise RuntimeError('Native cleanup entry preflight failed: ' + (result.stdout + result.stderr)[-5000:])
        receipt = read(root / 'probe_receipt.json')
        if receipt.get('passed') is not True:
            raise RuntimeError('Native cleanup entry did not produce a passing preflight receipt')
        inspection_job = attempt / 'inspection_job.json'
        save(inspection_job, dict(root=str(root), stage='cleanup', operation='default', phase='inspect'))
        inspector = Path(os.environ.get('AMODAL_MATE_CPU_PYTHON', sys.executable))
        if managed:
            command = sandbox + [str(inspector), '-B', str(wrapper), '--run', str(directory),
                '--delegate', str(source_root / 'stage_worker.py'), '--job', str(inspection_job),
                '--job-sha256', digest(inspection_job)]
        else:
            command = sandbox + [str(inspector), '-B', str(source_root / 'stage_worker.py'),
                '--job', str(inspection_job)]
        inspection = subprocess.run(command, capture_output=True, text=True, timeout=120,
            env=dict({k: v for k, v in os.environ.items() if k != 'AMODAL_MATE_API_KEY'}, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))
        if inspection.returncode:
            raise RuntimeError('Native cleanup inspection preflight failed: ' +
                (inspection.stdout + inspection.stderr)[-5000:])
        inspected = read(root / 'inspection/receipt.json')
        if inspected.get('hard_pass') is not True or inspected.get('GT_used') is not False:
            raise RuntimeError('Synthetic cleanup fixture failed independent native inspection: ' + str(inspected))
        receipt.update(independent_inspection_verified=True, synthetic_fixture=True,
            managed_wrapper_verified=managed,
            inspection_checks=inspected['checks'], inspection_interpreter=str(inspector))
        return dict(receipt, interpreter=str(interpreter), interpreter_sha256=digest(interpreter),
            native_common_sha256=digest(source_root.parents[3] / 'interface_batch_v2/scripts/common.py'),
            network_disabled=True, geometry_validated=False)


def solid_admission(directory):
    import workflow_resources_v1 as resources
    result = resources.admission(directory, require_lease=True)
    save(Path(directory) / 'engineering/solid_admission.json', result)
    if result.get('available') is not True:
        raise RuntimeError('Solid resource preflight blocked before model request: ' +
            str(result.get('reason') or dict(gpu=result.get('gpu'), resident=result.get('resident'))))
    return result


def ensure(controller):
    state = controller.state
    from . import numeric_sandbox
    if not enabled(state) and numeric_sandbox.POLICY not in state.spec:
        return True
    try:
        from .repair_approval_compatibility import checkpoint
        retained_repair = checkpoint(state)
        numeric_result = None
        if numeric_sandbox.enabled(state.spec):
            directory = state.directory / 'engineering'
            directory.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='numeric_probe_', dir=directory) as temporary:
                numeric_result = numeric_sandbox.probe(Path(temporary), state.spec)
            save(directory / 'numeric_capabilities.json', numeric_result)
        if not enabled(state):
            return True
        source_root = Path(controller.backend.services.base.HERE)
        interpreter = Path(os.environ['AMODAL_MATE_TRELLIS_PYTHON'])
        if not shutil.which('bwrap') or not interpreter.is_file():
            raise FileNotFoundError('Native cleanup interpreter or sandbox executable unavailable')
        admission = solid_admission(state.directory)
        result = probe(state.directory, source_root, interpreter)
        result['solid_admission'] = admission
        if retained_repair is not None:
            result['retained_repair_checkpoint'] = retained_repair
        if numeric_result is not None:
            result['numeric_capabilities'] = numeric_result
        save(state.directory / 'engineering/preflight.json', result)
        return True
    except (OSError, ImportError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        block(state, dict(category='engineering_preflight', error_type=type(error).__name__,
            reason=str(error)), location='before_first_model_request')
        return False
