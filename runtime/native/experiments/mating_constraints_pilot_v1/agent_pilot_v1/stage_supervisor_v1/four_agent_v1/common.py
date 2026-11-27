import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
SUP = HERE.parent
PROJECT = SUP.parents[3]
CPU = os.environ.get('AMODAL_MATE_CPU_PYTHON', sys.executable)
API_PYTHON = os.environ.get('AMODAL_MATE_CONTROLLER_PYTHON', sys.executable)
os.environ.setdefault('NUMBA_CACHE_DIR', str(HERE / 'cache/numba'))
ROLES = ('mm', 'trellis', 'assembly', 'global')
STAGES = ('mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly')
OWNERS = dict(zip(STAGES, ('mm', 'trellis', 'trellis', 'trellis', 'trellis', 'assembly', 'assembly', 'assembly')))
OUTPUTS = dict(mm=['mm'], trellis=['G4'], cleanup=['official_geometry_standard'],
    scale=['scale_then_axis_v1'], solid=['solid_repair_final', 'solid_repair_v2', 'solid_repair'],
    candidates=['agent_frozen'], repair=['stage_repair'], assembly=['stage_assembly'])
RUBRICS = dict(mm=['body_consistency', 'target_intent'], trellis=['body_consistency', 'target_intent'],
    cleanup=['preservation'], scale=['correspondence'], solid=['material_structure'],
    candidates=['target_identity'], repair=['edit_fidelity'], assembly=['target_fit'])


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def safe(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError('Writes must stay inside four_agent_v1')
    return path


def save(path, value):
    path = safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def manifest(root):
    root = Path(root)
    return {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob('*'))
        if path.is_file() and not path.is_symlink() and 'cache' not in path.parts and '__pycache__' not in path.parts}


def verify(root, hashes):
    root = Path(root).resolve()
    for name, checksum in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != checksum:
            raise ValueError('Frozen artifact changed: ' + name)


def copy_tree(source, destination):
    destination = safe(destination)
    if Path(source).is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def load(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def frozen_runtime():
    folders = [HERE, SUP, SUP / 'progress_control_v3', SUP / 'ball_socket_mm_v1',
        SUP / 'drawer_housing_v1', SUP / 'drawer_housing_v1/channel_assembly_v1',
        SUP / 'slot_slider_independence_v1', SUP.parent / 'adaptive_repair_v1',
        PROJECT / 'experiments/interface_batch_v2/scripts', PROJECT / 'methods/bore_regularization_v1',
        PROJECT / 'methods/shell_selection_v1']
    return ({str(path): digest(path) for folder in folders for path in folder.glob('*.py')}
        | {str(path): digest(path) for folder in ('knowledge', 'tools') for path in (HERE / folder).glob('*.py')})
