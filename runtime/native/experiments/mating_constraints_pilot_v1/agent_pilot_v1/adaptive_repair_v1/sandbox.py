import os
from pathlib import Path
import resource
import signal
import sys
import sysconfig
import subprocess
import time

from common import PROJECT, ROOT, digest, env, save

BASE = Path(sys.base_prefix)
NUMERIC = Path(os.environ.get('AMODAL_MATE_NUMERIC_PACKAGES', sysconfig.get_path('purelib')))
PACKAGES = ('numpy', 'numpy.libs', 'scipy', 'scipy.libs', 'trimesh', 'networkx', 'PIL', 'pillow.libs', 'packaging')
MAX_BYTES = 512 * 1024 * 1024


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    resource.setrlimit(resource.RLIMIT_AS, (16 * 1024**3, 16 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (96, 96))
    resource.setrlimit(resource.RLIMIT_NPROC, (4096, 4096))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def command(inputs, directory):
    result = ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL']
    for system in ('/usr/lib', '/lib', '/lib64'):
        result += ['--ro-bind', system, system]
    result += ['--ro-bind', str(BASE/'bin/python3.10'), '/runtime/bin/python3.10',
               '--ro-bind', str(BASE/'lib/python3.10'), '/runtime/lib/python3.10',
               '--tmpfs', '/runtime/lib/python3.10/site-packages',
               '--remount-ro', '/runtime/lib/python3.10/site-packages']
    for stem in ('libffi', 'libz', 'libbz2', 'liblzma', 'libexpat', 'libssl', 'libcrypto', 'libstdc++', 'libgcc_s'):
        for library in sorted((BASE/'lib').glob(stem+'.so*')):
            result += ['--ro-bind', str(library), '/runtime/lib/'+library.name]
    result += ['--setenv', 'LD_LIBRARY_PATH', '/runtime/lib']
    for package in PACKAGES:
        result += ['--ro-bind', str(NUMERIC/package), '/numeric/'+package]
    result += ['--ro-bind', str(PROJECT/'vendor/python'), '/vendor',
               '--proc', '/proc', '--dev', '/dev', '--remount-ro', '/dev',
               '--tmpfs', '/tmp', '--remount-ro', '/tmp',
               '--ro-bind', str(inputs), '/input',
               '--ro-bind', str(directory/'program.py'), '/program.py',
               '--ro-bind', str(ROOT/'sandbox_entry.py'), '/entry.py',
               '--bind', str(directory/'work'), '/work', '--chdir', '/work',
               '/runtime/bin/python3.10', '-I', '-B', '/entry.py']
    return result


def execute(code, inputs, directory, seconds=360):
    if not isinstance(code, str) or not 1 <= len(code.encode()) <= 24000:
        raise ValueError('Script must be 1..24000 bytes')
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'work').mkdir()
    (directory/'program.py').write_text(code)
    started = time.monotonic()
    status = 'executed'
    with (directory/'stdout.txt').open('wb') as stdout, (directory/'stderr.txt').open('wb') as stderr:
        process = subprocess.Popen(command(inputs, directory), env=env(), stdout=stdout, stderr=stderr,
                                   preexec_fn=limits, start_new_session=True)
        while process.poll() is None:
            files = list(directory.rglob('*'))
            total = sum(path.lstat().st_size for path in files if not path.is_symlink())
            if total > MAX_BYTES or len(files) > 100 or time.monotonic()-started > seconds:
                status = 'resource_limit'
                os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(.2)
        process.wait()
    if status == 'executed' and process.returncode:
        status = 'script_failed'
    artifacts = list((directory/'work').iterdir())
    if any(path.is_symlink() or not path.is_file() for path in artifacts):
        status = 'invalid_artifact'
    record = dict(status=status, returncode=process.returncode, seconds=time.monotonic()-started,
        stdout=(directory/'stdout.txt').read_text(errors='replace')[:12000],
        stderr=(directory/'stderr.txt').read_text(errors='replace')[:3000],
        code_sha256=digest(directory/'program.py'), network='isolated', credentials_mounted=False,
        GT_mounted=False, B_mounted=False, validators_mounted=False, geometry_acceptance=False)
    save(directory/'execution.json', record)
    return record
