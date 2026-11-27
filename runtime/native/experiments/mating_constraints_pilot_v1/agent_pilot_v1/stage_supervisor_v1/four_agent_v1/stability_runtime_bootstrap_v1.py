import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
VENDOR = HERE.parents[4] / 'vendor/python'


def bootstrap():
    if not VENDOR.is_dir():
        raise RuntimeError('Project geometry dependencies are unavailable: ' + str(VENDOR))
    sys.path[:] = [str(VENDOR), *[entry for entry in sys.path if entry != str(VENDOR)]]


def probe():
    bootstrap()
    import manifold3d
    import trimesh

    outer = trimesh.creation.box(extents=[1., 1., 1.])
    inner = trimesh.creation.box(extents=[.2, .2, .2])
    difference = trimesh.boolean.difference([outer, inner], engine='manifold')
    intersection = trimesh.boolean.intersection([outer, inner], engine='manifold')
    if not difference.is_volume or not intersection.is_volume or abs(difference.volume + intersection.volume - 1.) > 1e-8:
        raise RuntimeError('CPU geometry dependency probe failed')
    return dict(passed=True, python=sys.executable, manifold_path=manifold3d.__file__,
        difference_volume=float(difference.volume), intersection_volume=float(intersection.volume), gpu_used=False)


def cold_probe():
    environment = dict(os.environ, PYTHONPATH=str(HERE / 'vendor/controller_http'),
        PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    from common import CPU
    result = subprocess.run([CPU, '-B', str(Path(__file__).resolve()), '--probe'], cwd=HERE,
        env=environment, capture_output=True, text=True, timeout=90, check=True)
    return json.loads(result.stdout)


if __name__ == '__main__':
    if sys.argv[1:] != ['--probe']:
        raise SystemExit('Use --probe for a CPU-only dependency check')
    print(json.dumps(probe()))
