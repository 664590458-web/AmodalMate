"""Install the pinned controller, MM and TRELLIS environments for the public example."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MM_SOURCE = '6ea5d92d82c47cc184f4eb545534226c92cb23da'
TRELLIS_SOURCE = '75fbf0183001ed9876c8dbb35de6b68552ee08bd'


def run(*args, env=None):
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def checkout(folder, url, revision):
    target = ROOT / 'work/src' / folder
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run('git', 'clone', url, target)
    if not (target / '.git').is_dir() or subprocess.check_output(
        ['git', '-C', target, 'remote', 'get-url', 'origin'], text=True).strip() != url:
        raise ValueError(f'Unexpected source directory: {target}')
    run('git', '-C', target, 'diff', '--quiet', 'HEAD', '--')
    run('git', '-C', target, 'checkout', '--detach', revision)
    return target


def venv(name):
    path = ROOT / name
    if not (path / 'bin/python').is_file():
        run(sys.executable, '-m', 'venv', path)
    env = dict(os.environ, PATH=str(path/'bin') + os.pathsep + os.environ['PATH'], VIRTUAL_ENV=str(path))
    def pip(*args):
        run(path/'bin/python', '-m', 'pip', *args, env=env)
    return path/'bin/python', pip


def install():
    if sys.version_info[:2] != (3, 10) or not sys.platform.startswith('linux') or os.uname().machine != 'x86_64':
        raise ValueError('Installation requires Linux x86-64 and Python 3.10.')
    for binary in ('git', 'bwrap', 'nvidia-smi', 'nvcc', 'c++'):
        if not shutil.which(binary):
            raise ValueError(f'Missing system prerequisite: {binary}')
    if 'release 12.4,' not in subprocess.check_output(['nvcc', '--version'], text=True):
        raise ValueError('TRELLIS requires the CUDA 12.4 development toolkit (nvcc).')
    stamp = ROOT/'work/.installation-id'
    h = hashlib.sha256(str(ROOT).encode())
    for p in [Path(__file__), *sorted((ROOT/'environments').glob('*.txt')), ROOT/'tools/prepare_mm_backend.py', ROOT/'configs/mm_backend.json']:
        h.update(p.read_bytes())
    vendor = ROOT/'runtime/native/vendor'
    repair = ROOT/'runtime/native/experiments/interface_batch_v2/repair_vendor'
    wheels = ROOT/'work/wheels'
    ready = [ROOT/f'{env}/bin/python' for env in ('.venv','.venv-mm','.venv-trellis')]
    ready += [repair/'skimage', vendor/'trellis2/trellis2/__init__.py', vendor/'mm/FLUX-Controlnet-Inpainting/controlnet_flux.py']
    # manifold3d is shipped as a versioned extension, not a Python directory.
    if (stamp.is_file() and stamp.read_text().strip() == h.hexdigest() and all(p.exists() for p in ready)
            and any((vendor/'python').glob('manifold3d*so')) and len(list(wheels.glob('rtree-1.4.1-*.whl'))) == 1):
        print('Using existing project environments.', flush=True)
        return
    stamp.parent.mkdir(exist_ok=True); stamp.unlink(missing_ok=True)
    cpu, pip = venv('.venv')
    pip('install', '-r', 'environments/cpu.txt', '-r', 'environments/controller.txt', '-r', 'environments/plotting.txt')
    pip('install', '--no-deps', '--upgrade', '--target', vendor/'python', 'manifold3d==3.2.1', 'embreex==2.17.7.post7', 'shapely==2.1.2')
    pip('install', '--no-deps', '--upgrade', '--target', repair, '-r', 'environments/solid.txt')
    pip('download', '--only-binary=:all:', '--no-deps', 'rtree==1.4.1', '-d', wheels)
    mm, pip = venv('.venv-mm')
    pip('install', 'torch==2.4.1', 'torchvision==0.19.1', '--index-url', 'https://download.pytorch.org/whl/cu121')
    pip('install', '-r', 'environments/mm.txt')
    if not (vendor/'mm/FLUX-Controlnet-Inpainting').exists():
        flux = checkout('flux', 'https://github.com/alimama-creative/FLUX-Controlnet-Inpainting', MM_SOURCE)
        attention = subprocess.check_output([mm, '-c', 'from importlib.metadata import distribution; print(distribution("diffusers").locate_file("diffusers/models/attention_processor.py"))'], text=True).strip()
        run(cpu, '-B', 'tools/prepare_mm_backend.py', '--upstream', flux, '--attention-source', attention)
    run(cpu, '-B', 'tools/check.py', 'mm-backend')
    _, pip = venv('.venv-trellis')
    pip('install', 'torch==2.6.0', 'torchvision==0.21.0', '--index-url', 'https://download.pytorch.org/whl/cu124')
    pip('install', '-r', 'environments/trellis.txt', 'setuptools>=64', 'wheel', 'packaging', 'psutil')
    pip('install', '--no-build-isolation', 'flash-attn==2.7.3')
    pip('install', '--no-build-isolation',
        'git+https://github.com/JeffreyXiang/CuMesh.git@12289e1062f0603f2f0d0771b02e1395d247f26f',
        'git+https://github.com/JeffreyXiang/FlexGEMM.git@6dd94a859c26ee8246888502eada3dd8ad85532e',
        'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae')
    src = checkout('TRELLIS.2', 'https://github.com/microsoft/TRELLIS.2', TRELLIS_SOURCE)
    run('git', '-C', src, 'submodule', 'update', '--init', '--recursive')
    pip('install', '--no-build-isolation', '--no-deps', src/'o-voxel')
    shutil.copytree(src/'trellis2', vendor/'trellis2/trellis2', dirs_exist_ok=True)
    stamp.write_text(h.hexdigest() + '\n')


if __name__ == '__main__':
    try:
        install()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Installation failed: {exc}')
