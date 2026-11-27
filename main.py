"""Install AmodalMate and run the included four-agent assembly example."""
import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
CPU = ROOT / '.venv/bin/python'
TASK = ROOT / 'work/cases/example_15918_v1/task.json'
ASSETS = ('AMODAL_MATE_DATA_DIR', 'FLUX_MODEL_PATH', 'FLUX_CONTROLNET_PATH',
          'AMODAL_MATE_TRELLIS_DIR', 'AMODAL_MATE_DINO_DIR')
PRIVATE = ('AMODAL_MATE_API_KEY', 'AMODAL_MATE_BASE_URL', 'AMODAL_MATE_MODEL')
ROLES = ('MM', 'TRELLIS')


def config():
    """Read literal KEY=value entries; the caller's exported settings take precedence."""
    env = dict(os.environ)
    path = ROOT / '.env'
    allowed = set(PRIVATE + ASSETS) | {'AMODAL_MATE_NUMERIC_PACKAGES', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'}
    allowed.update(f'AMODAL_MATE_{role}_{key}' for role in ROLES for key in ('PYTHON','DEVICE'))
    for n, line in enumerate(path.read_text().splitlines() if path.exists() else [], 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        key, sep, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if not sep or key not in allowed:
            raise ValueError(f'Unknown setting or invalid assignment in .env at line {n}')
        if value[:1] in ('"', "'") and value[-1:] == value[0]:
            value = value[1:-1]
        if value:
            env.setdefault(key, value)
    for key in ASSETS:
        p = Path(env.get(key, ''))
        if not p.is_absolute() or not p.is_dir():
            raise ValueError(f'Set {key} to an existing absolute directory in .env or your environment.')
    for role in ROLES:
        key = f'AMODAL_MATE_{role}_DEVICE'
        index = env.setdefault(key, '0')
        if not index.isascii() or not index.isdecimal() or str(int(index)) != index:
            raise ValueError(f'Invalid GPU index in {key}')
        env.setdefault(f'AMODAL_MATE_{role}_PYTHON', str(ROOT/f'.venv-{role.lower()}/bin/python'))
    base = env.get(PRIVATE[1], '')
    u = urlsplit(base)
    if not (u.hostname and u.username is None and u.password is None and not u.query and not u.fragment
            and (u.scheme == 'https' or (u.scheme == 'http' and u.hostname in ('localhost','127.0.0.1','::1')))):
        raise ValueError('Set AMODAL_MATE_BASE_URL to your provider’s HTTPS API base URL.')
    if not env.get(PRIVATE[0]) and sys.stdin.isatty():
        env[PRIVATE[0]] = getpass.getpass('Controller API key: ')
    if not env.get(PRIVATE[0]) or any(not 33 <= ord(c) <= 126 for c in env[PRIVATE[0]]):
        raise ValueError('Set AMODAL_MATE_API_KEY or run interactively to enter it.')
    return env


def without_controller(env):
    return {k:v for k,v in env.items() if k not in PRIVATE}


def start(args):
    work = ROOT/'work'
    work.mkdir(exist_ok=True)
    with (work/'.deploy.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another deployment is active in this checkout.') from None
        if args.send and TASK.parent.exists():
            raise ValueError('This checkout already contains a prepared task. No existing run will be overwritten or replayed.')
        env = config() if args.send else {}
        subprocess.run([sys.executable, '-B', 'tools/install.py'], cwd=ROOT,
                       env=without_controller(os.environ), check=True)
        if not args.send:
            print('Installation complete. No task or API request was started.')
            return
        plain = without_controller(env)
        wheels = list((work/'wheels').glob('rtree-1.4.1-*.whl'))
        if len(wheels) != 1:
            raise ValueError('Expected exactly one rtree 1.4.1 wheel in work/wheels.')
        subprocess.run([CPU,'-B','tools/prepare_run.py','--data',env[ASSETS[0]],'--rtree-wheel',wheels[0],
                        *(['--starter'] if args.starter else [])], cwd=ROOT, env=plain, check=True)
        task = json.loads(TASK.read_text()); run = Path(task['run']); pool = run.parents[1]/'resident_pool_v1'
        cli = [CPU,'-B','tools/run_single_case.py',TASK]
        print('Starting GPU workers…', flush=True)
        service = subprocess.Popen([*cli,'--serve-workers'], cwd=ROOT, env=plain, start_new_session=True)
        hostfile = pool/'host.json'
        try:
            wait = json.loads((ROOT/'configs/example_defaults.json').read_text())['execution']['service_wait_seconds']
            deadline = time.monotonic() + wait + 1800 + 30
            while service.poll() is None:
                if hostfile.is_file():
                    host = json.loads(hostfile.read_text())
                    if host.get('status') == 'ready' and owns_host(service, host):
                        break
                    if host.get('status') in ('degraded','failed','stopped'):
                        raise ValueError('GPU workers are unavailable; see their logs in the case runtime.')
                if time.monotonic() >= deadline:
                    raise ValueError('Timed out waiting for the GPU workers.')
                time.sleep(1)
            else:
                raise ValueError('GPU launcher exited before its workers were ready.')
            # --send runs the existing bound preflight before it can issue a paid request.
            subprocess.run([*cli,'--send'], cwd=ROOT, env=env, check=True)
            print(f'Accepted assembly: see {run / "delivery/manifest.json"}')
        finally:
            if service.poll() is None:
                # Let the existing launcher stop and reap its own pool. Never stop a foreign pool.
                os.kill(service.pid, signal.SIGINT)
                try:
                    service.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(service.pid, signal.SIGTERM)
                    service.wait(timeout=10)


def owns_host(service, host):
    pid = host.get('process', {}).get('pid')
    if not isinstance(pid, int):
        return False
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return int(fields[1]) == service.pid and fields[19] == str(host['process']['ticks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--install-only', action='store_true', help='install dependencies without inference')
    mode.add_argument('--send', action='store_true', help='install if needed and authorize paid inference')
    parser.add_argument('--starter', action='store_true', help='use the bundled starter notes instead of empty memory')
    args = parser.parse_args()
    if args.starter and not args.send:
        parser.error('--starter requires --send')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        start(args)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'Deployment stopped: {exc}\n')


if __name__ == '__main__':
    main()
