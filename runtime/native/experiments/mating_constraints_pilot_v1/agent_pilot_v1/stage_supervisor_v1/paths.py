import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
AGENT = ROOT.parent
PILOT = AGENT.parent
PROJECT = PILOT.parents[1]
OLD = AGENT/'unseen_review_v1'
CPU = os.environ.get('AMODAL_MATE_CPU_PYTHON', sys.executable)
LIBRARY = PROJECT/'experiments/interface_batch_v2/scripts'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', value):
        raise ValueError('Invalid identifier')
    return value


def inside(path, root=ROOT):
    path = Path(path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Outside independent supervisor directory')
    return path


def save(path, value, replace=False):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def manifest(directory):
    return {str(path.relative_to(directory)): digest(path) for path in sorted(directory.rglob('*'))
            if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts}


def verify(directory, files):
    for name, checksum in files.items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != checksum:
            raise ValueError('Artifact changed: '+name)


def load(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def environment(workspace, gpu=None):
    output = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HOME=str(workspace/'cache'))
    for key in list(output):
        if any(term in key.upper() for term in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
            output.pop(key)
    for key in ('TMPDIR', 'NUMBA_CACHE_DIR', 'XDG_CACHE_HOME', 'MPLCONFIGDIR'):
        directory = workspace/'cache'/key.lower()
        directory.mkdir(parents=True, exist_ok=True)
        output[key] = str(directory)
    if gpu is not None:
        output['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return output
