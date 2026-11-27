import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from common import HERE, digest, read, save

RELATIVE = 'outputs/official_geometry_standard/G4'
TARGET = 12000
IMPLEMENTATION_SHA256 = digest(HERE / 'cleanup_proxy_v1.py')


def arrays(path):
    import numpy as np
    if path.is_symlink() or not path.is_file():
        raise ValueError('Fit proxy requires regular native mesh files')
    with np.load(path, allow_pickle=False) as data:
        vertices, faces = data['vertices'], data['faces']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or vertices.dtype.kind not in 'fiu' or not np.isfinite(vertices).all()):
        raise ValueError('Fit proxy received invalid native vertices')
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Fit proxy received invalid triangle indices')
    return vertices, faces


def paths(root):
    root = Path(root).resolve()
    directory = root / RELATIVE
    if directory.resolve() != directory:
        raise ValueError('Fit proxy destination must remain inside the current workspace')
    return directory / 'raw.npz', directory / 'fit_proxy.npz', directory / 'fit_proxy_provenance.json'


def binding(source):
    if source.is_symlink() or not source.is_file():
        raise ValueError('Current cleanup raw mesh is missing or not regular')
    return dict(source_sha256=digest(source), method='official_cumesh_simplify', target_faces=TARGET,
        implementation_sha256=IMPLEMENTATION_SHA256, units='native', B_used=False, GT_used=False)


def valid(root):
    source, proxy, record = paths(root)
    expected = binding(source)
    if not proxy.is_file() or proxy.is_symlink() or not record.is_file() or record.is_symlink():
        return False
    try:
        saved = read(record)
        if saved != dict(expected, proxy_sha256=digest(proxy)):
            return False
        arrays(proxy)
    except (ValueError, KeyError, OSError):
        return False
    return True


def ensure(root, gpu, newly_cleaned_default=False):
    source, proxy, record = paths(root)
    expected = binding(source)
    if valid(root):
        return dict(reused=True, **read(record))
    if newly_cleaned_default:
        arrays(proxy)
        save(record, dict(expected, proxy_sha256=digest(proxy)))
    else:
        if gpu is None or isinstance(gpu, bool) or not str(gpu).strip():
            raise ValueError('Fit proxy preparation requires the existing authorized cleanup GPU assignment')
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1')
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        subprocess.run([environment['AMODAL_MATE_TRELLIS_PYTHON'], '-B', str(HERE / 'cleanup_proxy_v1.py'), '--root', str(root),
            '--source-sha256', expected['source_sha256']], env=environment, check=True)
    if not valid(root) or digest(source) != expected['source_sha256']:
        raise ValueError('Fit proxy provenance failed; scale must not execute')
    return dict(reused=False, **read(record))


def build(root, expected_source):
    import numpy as np
    import torch
    import cumesh
    source, proxy, record = paths(root)
    expected = binding(source)
    if expected['source_sha256'] != expected_source:
        raise ValueError('Cleanup mesh changed before proxy preparation')
    vertices, faces = arrays(source)
    mesh = cumesh.CuMesh()
    mesh.init(torch.tensor(vertices, dtype=torch.float32, device='cuda'),
        torch.tensor(faces, dtype=torch.int32, device='cuda'))
    mesh.simplify(TARGET, verbose=False)
    proxy_vertices, proxy_faces = mesh.read()
    with tempfile.NamedTemporaryFile(dir=proxy.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, vertices=proxy_vertices.cpu().numpy(), faces=proxy_faces.cpu().numpy())
        arrays(temporary)
        if digest(source) != expected_source:
            raise ValueError('Cleanup mesh changed during proxy preparation')
        temporary.replace(proxy)
        save(record, dict(expected, proxy_sha256=digest(proxy)))
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-sha256', required=True)
    arguments = parser.parse_args()
    build(arguments.root, arguments.source_sha256)
