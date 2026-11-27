import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from common import HERE, digest, object_hash, read, save
from unattended_policy_v1 import POLICY, event, remaining_seconds, verify_binding

def process_identity(pid):
    try:
        fields = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), ticks=fields[19], group=int(fields[2]), state=fields[0])
    except (FileNotFoundError, ProcessLookupError):
        return None

def same_process(identity):
    current = process_identity(identity['pid']) if identity else None
    return bool(current and current['ticks'] == identity['ticks'] and (current['state'] != 'Z'))

class AdoptedProcess:

    def __init__(self, identity):
        (self.identity, self.pid) = (identity, identity['pid'])

    def poll(self):
        return None if same_process(self.identity) else 0

    def wait(self):
        while self.poll() is None:
            time.sleep(0.05)
        return 0

def process_tree(pid):
    (pending, seen, rss) = ([pid], set(), 0)
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            for line in Path('/proc/%d/status' % current).read_text().splitlines():
                if line.startswith('VmRSS:'):
                    rss += int(line.split()[1]) * 1024
            for task in Path('/proc/%d/task' % current).iterdir():
                pending.extend((int(child) for child in (task / 'children').read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return dict(rss_bytes=rss, processes=len(seen))

def terminate_owned(process, grace=2.0):
    if process.poll() is not None:
        return
    identity = process_identity(process.pid)
    descendants = []
    pending = [process.pid]
    while pending:
        pid = pending.pop()
        try:
            children = {int(child) for task in Path('/proc/%d/task' % pid).iterdir() for child in (task / 'children').read_text().split()}
        except (FileNotFoundError, ProcessLookupError):
            children = set()
        for child in children:
            record = process_identity(child)
            if record and record not in descendants:
                descendants.append(record)
                pending.append(child)
    targets = [*reversed(descendants), identity]
    for target in targets:
        if same_process(target):
            try:
                os.kill(target['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    for target in targets:
        if same_process(target):
            try:
                os.kill(target['pid'], signal.SIGKILL)
            except ProcessLookupError:
                pass
    process.wait()

def worker_command(command, directory):
    if not isinstance(command, (tuple, list)) or '--job' not in command:
        return None
    if len(command) < 5 or Path(command[2]).parent != HERE:
        return None
    job = Path(command[command.index('--job') + 1])
    if job.is_symlink() or job != job.resolve() or (not job.is_relative_to(directory)):
        raise PermissionError('Managed worker job is outside its current run')
    if job.name not in ('worker_job.json', 'inspection_job.json', 'diagnostic_job.json', 'region_job.json'):
        return None
    return job

def output_receipts(root, payload):
    (phase, operation) = (payload.get('phase'), payload.get('operation'))
    if phase == 'inspect':
        (name, key) = ('inspection/receipt.json', 'hard_pass')
    elif operation in ('diagnose', 'known_diagnostic', 'assembly_bundle', 'render_views'):
        (name, key) = ('diagnosis.json', None)
    elif operation == 'inspect_b':
        (name, key) = ('B_diagnosis.json', None)
    elif operation == 'region':
        (name, key) = ('region.jpg', 'image')
    else:
        (name, key) = ('worker_result.json', 'completed')
    path = root / name
    if path.is_symlink() or not path.is_file() or (not path.resolve().is_relative_to(root.resolve())):
        raise ValueError('Worker returned without its required regular output: ' + name)
    if key == 'image':
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
    else:
        value = read(path)
        if not isinstance(value, dict) or (key and type(value.get(key)) is not bool):
            raise ValueError('Worker output does not satisfy its phase contract: ' + name)
        if key == 'completed' and value[key] is not True:
            raise ValueError('Successful worker exit has an incomplete execution receipt')
    return {name: digest(path)}

class WorkerExecutor:

    def __init__(self, directory, services):
        self.services = services
        (self.directory, self.original_run) = (Path(directory), services.run)
        self.limits = verify_binding(self.directory)['settings']
        workflow = read(self.directory / 'spec.json').get('workflow_convergence_v1')
        if workflow:
            self.limits = dict(self.limits, inspection_seconds=workflow['settings']['inspection_seconds'])

    def __call__(self, command, *args, **kwargs):
        job = worker_command(command, self.directory)
        if job is None:
            return self.original_run(command, *args, **kwargs)
        if args or kwargs.get('capture_output') or kwargs.get('input') is not None or kwargs.get('check'):
            raise ValueError('Managed workers require the existing streamed-log execution contract')
        payload = read(job)
        from resource_validation_recovery_v1 import execution_limits
        from pipeline_core import solid_capacity
        spec = read(self.directory / 'spec.json')
        expanded_solid = solid_capacity.expanded_worker(spec, payload)
        limits = (solid_capacity.execution_limits(spec, payload, self.limits) if expanded_solid
            else execution_limits(self.directory, payload, self.limits))
        root = Path(payload['root'])
        if root != root.resolve() or not root.is_relative_to(job.parent / 'workspace/cases'):
            raise PermissionError('Managed worker root differs from its job workspace')
        resident = Path(command[2]).name == 'serial_resident_v1.py'
        generation = payload.get('stage') in ('mm', 'trellis') and payload.get('operation') == 'default' and (payload.get('phase') == 'execute')
        phase = payload.get('phase') or 'diagnostic'
        key = 'generation_seconds' if generation else 'inspection_seconds' if phase == 'inspect' else 'diagnostic_seconds' if phase == 'diagnostic' else 'worker_seconds'
        seconds = min(limits[key], self.services.remaining(self.directory), kwargs.pop('timeout', float('inf')))
        identity = object_hash([str(job), digest(job), digest(self.directory / 'spec.json'), command])
        record_path = self.directory / 'unattended/workers' / (identity + '.json')
        if record_path.exists():
            raise RuntimeError('Worker already dispatched; reconcile its receipt, never replay it blindly')
        record = dict(id=identity, job=str(job), job_sha256=digest(job), phase=phase, stage=payload.get('stage'), root=str(root), state='prepared', command=list(command), resident=resident, generation=generation, seconds_limit=seconds, memory_limit_gib=limits['worker_memory_gib'], started_at=time.time(), geometry_verdict='not_established')
        save(record_path, record)
        if seconds <= 0:
            return self.failure(record_path, record, 'run_budget', root, 124)
        if expanded_solid:
            admission = solid_capacity.check_resources(root)
            record['capacity_admission'] = admission
            save(record_path, record)
            if not admission['passed']:
                result = self.failure(record_path, record, 'worker_execution', root, 125)
                if admission['free_disk_bytes'] < admission['retained_disk_floor_bytes']:
                    raise OSError(errno.ENOSPC, 'Expanded solid worker cannot launch below the disk safety floor')
                return result
        actual = list(command)
        if not resident:
            actual = [command[0], '-B', str(HERE / 'workflow_worker_v1.py'), '--delegate', command[2], '--job', str(job), '--job-sha256', digest(job), '--run', str(self.directory)]
            from .numeric_policy import enabled as numeric_enabled
            from .numeric_sandbox import enabled as sandbox_enabled
            spec = read(self.directory / 'spec.json')
            from .solid_workload import enabled as workload_enabled
            from .solid_preparation import enabled as preparation_enabled
            from .agent_quality import enabled as quality_enabled
            if sandbox_enabled(spec) or (payload.get('stage') == 'assembly' and numeric_enabled(spec)) or workload_enabled(spec) or preparation_enabled(spec) or quality_enabled(spec):
                actual[2] = str(Path(__file__).with_name('numeric_worker.py'))
            from .assembly_display import enabled as display_enabled
            if payload.get('stage') == 'assembly' and payload.get('phase') in ('execute', 'inspect') and display_enabled(spec):
                actual = [command[0], '-B', str(Path(__file__).with_name('assembly_display_worker.py')),
                    '--source-root', str(HERE), '--run', str(self.directory),
                    '--job', str(job), '--job-sha256', digest(job)]
        options = dict(kwargs, start_new_session=True)
        options.pop('text', None)
        options.pop('encoding', None)
        process = None
        for index in range(self.limits['launch_retries'] + 1):
            try:
                process = self.services.launch(actual, **options)
                break
            except OSError as error:
                if error.errno not in (errno.EAGAIN, errno.EBUSY) or index == self.limits['launch_retries']:
                    record.update(error_type=type(error).__name__, errno=error.errno)
                    if error.errno == errno.ENOSPC:
                        raise
                    return self.failure(record_path, record, 'worker_launch', root, 125)
                event(self.directory, 'worker_launch_retry', job=str(job), attempt=index + 1)
                time.sleep(0.2)
        record.update(state='running', process=process_identity(process.pid))
        save(record_path, record)
        (started, heartbeat, fault) = (time.monotonic(), 0.0, None)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                resources = process_tree(process.pid)
                if elapsed >= seconds:
                    fault = 'worker_timeout'
                elif resources['rss_bytes'] > limits['worker_memory_gib'] * 1024 ** 3:
                    fault = 'worker_memory'
                elif expanded_solid:
                    fault = solid_capacity.disk_fault(root)
                if elapsed >= heartbeat:
                    record.update(seconds=elapsed, resources=resources, updated_at=time.time())
                    save(record_path, record)
                    save(self.directory / 'unattended/worker_progress.json', record)
                    print(json.dumps(dict(event='worker_progress', stage=record['stage'], phase=phase, seconds=round(elapsed, 1), rss_mib=round(resources['rss_bytes'] / 1024 ** 2))), flush=True)
                    heartbeat = elapsed + self.limits['heartbeat_seconds']
                if fault:
                    record.update(seconds=elapsed, resources=resources, updated_at=time.time(), trigger_resources=resources, trigger_seconds=elapsed)
                    save(record_path, record)
                    break
                time.sleep(min(0.5, max(0.01, seconds - elapsed)))
        finally:
            terminate_owned(process)
        resident_receipt = root / 'worker_result.json'
        reconciled = resident and (fault or process.returncode != 0) and resident_receipt.is_file() and (not resident_receipt.is_symlink()) and (read(resident_receipt).get('completed') is True) and isinstance(read(resident_receipt).get('resident'), dict)
        if reconciled:
            record.update(state='completed', returncode=0, original_returncode=process.returncode, finished_at=time.time(), transport_reconciled=True, independent_inspection_pending=True, receipts={'worker_result.json': digest(resident_receipt)})
            save(record_path, record)
            event(self.directory, 'resident_receipt_recovered', worker=identity, generation_replayed=False)
            return subprocess.CompletedProcess(command, 0)
        if fault:
            result = self.failure(record_path, record, fault, root, 124)
            if fault == 'shared_storage':
                raise OSError(errno.ENOSPC, 'Expanded solid worker stopped at the retained 10 GiB disk floor')
            return result
        record.update(state='completed' if process.returncode == 0 else 'failed', returncode=process.returncode, finished_at=time.time(), seconds=time.monotonic() - started)
        if process.returncode == 0:
            try:
                record['receipts'] = output_receipts(root, payload)
            except (OSError, ValueError) as error:
                record['output_error'] = str(error)[:1200]
                return self.failure(record_path, record, 'worker_output_contract', root, 125)
        save(record_path, record)
        return subprocess.CompletedProcess(command, process.returncode)

    def failure(self, path, record, category, root, returncode):
        record.update(state='failed', category=category, returncode=returncode, finished_at=time.time())
        save(path, record)
        failure = dict(error_type='ExecutionResourceFailure', category=category, geometry_verdict='not_established', reason='Execution did not establish a geometric verdict: ' + category, worker_record=str(path), resident_job_may_still_be_running=record['resident'])
        save(root / 'execution_fault.json', failure)
        if not (root / 'failure.json').exists():
            save(root / 'failure.json', failure)
        event(self.directory, 'worker_failed', category=category, worker=record['id'])
        return subprocess.CompletedProcess(record['command'], returncode)
