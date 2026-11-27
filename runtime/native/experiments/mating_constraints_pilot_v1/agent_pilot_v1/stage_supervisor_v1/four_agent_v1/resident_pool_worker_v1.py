import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import sys
import traceback

from common import read, save
from resident_generation_v1 import GenerationEngine
from resident_protocol_v1 import receive
from unattended_execution_v1 import process_identity
import resident_pool_v1 as pool_api


def serve(pool, role, endpoint, engine, stop=None):
    configured = pool_api.identity(pool)
    directory = Path(pool) / 'services' / role
    seen = set()

    def health():
        result = dict(status='ready', pool_id=configured['pool_id'], pid=os.getpid(), role=role,
            process=process_identity(os.getpid()), jobs=engine.jobs, model_loads=engine.loads)
        if hasattr(engine, 'residency_status'):
            result['gpu_memory'] = engine.residency_status()
        return result

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(endpoint)
        os.chmod(endpoint, 0o600)
        listener.listen(8)
        listener.settimeout(.5)
        save(directory / 'status.json', health())
        while stop is None or not stop.is_set():
            try:
                connection, _ = listener.accept()
            except socket.timeout:
                continue
            failed = False
            with connection:
                try:
                    connection.settimeout(30)
                    payload = receive(connection)
                    if payload.get('operation') == 'health':
                        result = health()
                    elif payload.get('operation') == 'generate':
                        settings, root = pool_api.validate_job(payload['job'], payload['sha256'], role, pool, endpoint)
                        if payload['job'] in seen:
                            raise ValueError('Duplicate generation request; never automatically replayed')
                        seen.add(payload['job'])
                        save(directory / 'status.json', dict(health(), status='busy', job=payload['job']))
                        try:
                            engine.pool_audit_active = True
                            result = engine.generate(settings, root)
                        except Exception:
                            failed = True
                            raise
                        finally:
                            engine.pool_audit_active = False
                        save(directory / 'status.json', health())
                    else:
                        raise ValueError('Unknown resident operation')
                except Exception as error:
                    traceback.print_exc()
                    result = dict(completed=False, error_type=type(error).__name__, reason=str(error)[:2000])
                try:
                    connection.sendall(json.dumps(result).encode() + b'\n')
                except OSError:
                    pass
            if failed:
                save(directory / 'status.json', dict(health(), status='failed', reason=result,
                    generation_not_replayed=True))
                return 1
    return 0


class PerJobEngine:
    """Keep the authenticated endpoint alive, but never import CUDA in its parent process."""

    def __init__(self, role, directory):
        self.role, self.directory = role, directory
        self.loads = self.jobs = 0

    def generate(self, settings, root):
        import fcntl
        from gpu_solid_v1 import ensure_lock
        # MM, TRELLIS and solidification use the same exclusive compute lock.
        # The child inherits the lock, so the device is held through child teardown.
        with ensure_lock().open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            parent = os.getpid()
            pid = os.fork()
            if pid == 0:
                try:
                    if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0 or os.getppid() != parent:
                        raise RuntimeError('Generation endpoint exited')
                    engine = GenerationEngine(self.role, self.directory, device_residency='cpu_offload')
                    engine.warmup()
                    sys.addaudithook(engine.audit)
                    engine.generate(settings, root)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            if status != 0:
                raise RuntimeError(f'{self.role} generation child exited with status {os.waitstatus_to_exitcode(status)}; see host.log')
            result = read(root / 'worker_result.json')
            if result.get('completed') is not True:
                raise RuntimeError('Generation child did not complete')
            self.loads += 1
            self.jobs += 1
            return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--role', choices=['mm', 'trellis'], required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    args = parser.parse_args()
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != args.parent_pid:
        raise RuntimeError('Resident worker must be owned by its live pool host')
    configured = pool_api.identity(args.pool)
    directory = args.pool / 'services' / args.role
    directory.mkdir(parents=True, exist_ok=True)
    if configured['binding']['device_residency'] == 'per_job':
        return serve(args.pool, args.role, args.endpoint, PerJobEngine(args.role, directory))
    engine = GenerationEngine(args.role, directory,
        device_residency=configured['binding']['device_residency'])
    engine.pool_audit_active = False
    save(directory / 'status.json', dict(status='loading', pid=os.getpid(), role=args.role))
    engine.warmup()

    def audit(event, arguments):
        if engine.pool_audit_active:
            engine.audit(event, arguments)

    sys.addaudithook(audit)
    return serve(args.pool, args.role, args.endpoint, engine)


if __name__ == '__main__':
    raise SystemExit(main())
