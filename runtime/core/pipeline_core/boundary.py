from contextlib import ExitStack, contextmanager
from pathlib import Path

from .processes import same_process
from .storage import digest, lock, read


UNFINISHED = frozenset(('reserved', 'started', 'running', 'uncertain'))


def assert_unused(directory):
    directory = Path(directory)
    state = read(directory / 'state.json')
    if (state.get('attempts') or state.get('diagnostics') or state.get('transactions')
            or state.get('experiences') or state.get('memory_start_snapshot')
            or any(state.get('histories', {}).values()) or any(directory.glob('agents/*/api_ledger.json'))):
        raise ValueError('Only a never-started run can receive a new runtime binding')
    if state['status'] != 'active':
        raise ValueError('Do not reopen a paused, cancelled or terminal run')
    return state


def assert_idle(root, batch, alive=same_process):
    root, batch = Path(root), Path(batch)
    queue = read(batch / 'queue.json')
    if queue.get('current') or queue.get('status') in ('running', 'starting'):
        raise ValueError('Batch has not reached a committed idle boundary')
    if not read(batch / 'queue_pause.json').get('paused'):
        raise ValueError('A separately authorized dispatch hold is required')
    child = batch / 'active_child.json'
    if child.exists() and alive(read(child).get('process')):
        raise ValueError('Batch child is alive')
    for row in queue['cases']:
        directory = root / 'runs' / row['run_name']
        state = read(directory / 'state.json')
        if any(record.get('status') in UNFINISHED
                for key in ('attempts', 'diagnostics', 'transactions') for record in state.get(key, [])):
            raise ValueError('Uncommitted execution: ' + row['run_name'])
        progress = directory / 'unattended/worker_progress.json'
        if progress.exists() and alive(read(progress).get('process')):
            raise ValueError('Worker is alive: ' + row['run_name'])
    return queue


@contextmanager
def dispatch_boundary(root, batches, expected, dispatch_lock):
    root = Path(root)
    with ExitStack() as stack:
        stack.enter_context(lock(dispatch_lock))
        for batch in sorted(map(Path, batches)):
            if not batch.resolve().is_relative_to((root / 'batches').resolve()):
                raise ValueError('Unexpected batch path')
            queue = read(batch / 'queue.json')
            for row in sorted(queue['cases'], key=lambda row: row['run_name']):
                directory = (root / 'runs' / row['run_name']).resolve()
                if not directory.is_relative_to((root / 'runs').resolve()):
                    raise ValueError('Run path escapes the bound workspace')
                if row['status'] == 'pending':
                    stack.enter_context(lock(directory / 'runner.lock'))
            assert_idle(root, batch)
        for name, checksum in expected.items():
            if digest(name) != checksum:
                raise ValueError('Boundary changed since authorization: ' + name)
        yield


def protected_hashes(directory):
    directory = Path(directory)
    files = [directory / name for name in ('inputs.json', 'resource_usage.json', 'authorization.json')]
    files.extend(directory.glob('agents/*/api_ledger.json'))
    files.extend(path for path in (directory / 'memory').rglob('*') if path.is_file())
    return {str(path): digest(path) for path in files if path.is_file()}
