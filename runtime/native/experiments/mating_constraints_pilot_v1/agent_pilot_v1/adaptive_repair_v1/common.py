import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
AGENT = ROOT.parent
PILOT = AGENT.parent
PROJECT = PILOT.parents[1]
OLD = AGENT / 'unseen_review_v1'
CPU = os.environ.get('AMODAL_MATE_CPU_PYTHON', sys.executable)
CASES = ('case_034', 'case_085')
STAGES = {
    'decoded': 'outputs/G4/decoded_before_native_cleanup.npz',
    'native': 'outputs/G4/raw.npz',
    'standard': 'outputs/official_geometry_standard/G4/raw.npz',
    'solid': 'outputs/solid_repair_final/raw.npz',
}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('New experiment writes only')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def geometry():
    sys.path.insert(0, str(PROJECT / 'vendor/python'))
    return load('adaptive_bore', PROJECT / 'methods/bore_regularization_v1/repair_bore.py')


def env():
    return dict(PATH='/usr/bin:/bin', HOME='/tmp', LANG='C.UTF-8', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')


def guard(allow_b=False):
    paths = load('worker_paths', PROJECT / 'experiments/interface_batch_v2/scripts/worker_paths.py')
    denied = paths.private_roots()
    def audit(event, arguments):
        if event != 'open' or not arguments or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        if {'scoring', 'scoring_only', 'selection_private', 'review', 'delivery', 'screening_only'}.intersection(path.parts):
            raise PermissionError('No GT or GT-derived reports in prediction')
        if paths.private_file(path, denied):
            raise PermissionError('No source CAD')
        if not allow_b and path.name.startswith('B_'):
            raise PermissionError('No B before A freeze')
        flags = arguments[2] if len(arguments) > 2 else 0
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if paths.outside_workspace(path, ROOT):
                raise PermissionError('Frozen experiments are read-only')
    sys.addaudithook(audit)
