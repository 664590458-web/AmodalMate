import ast
import copy
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from .layout import CHECKOUT
from .storage import digest, read, verify_files
from . import numeric_plotting


POLICY = 'numeric_sandbox_capabilities_v1'
WHEEL_SHA256 = '12de4578f1b3381a93a655846900be4e3d5f4cd5e306b8b00aa77c1121dc7e8c'
ASSETS = (CHECKOUT / 'work/dependencies') / ('rtree-1.4.1-' + WHEEL_SHA256[:16])
COMPONENTS = ('rtree', 'rtree.libs', 'rtree-1.4.1.dist-info')
ACTIVE = ContextVar('numeric_sandbox_scope', default=None)
PROBE = '''import json, socket
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trimesh.ray.ray_pyembree import RayMeshIntersector
mesh = trimesh.creation.box(extents=[2., 2., 2.])
points = np.array([[3., 0., 0.], [0., 0., 0.], [0., 0., 1.], [1., 1., 1.]])
closest, distance, face = trimesh.proximity.closest_point(mesh, points)
reference, brute_distance, brute_face = trimesh.proximity.closest_point_naive(mesh, points)
assert np.allclose(distance, [2., 1., 0., 0.], atol=1e-12, rtol=0)
assert np.allclose(distance, brute_distance, atol=1e-12, rtol=0)
assert np.allclose(np.linalg.norm(points-closest, axis=1), distance)
assert ((face >= 0) & (face < len(mesh.faces))).all()
assert np.allclose(trimesh.proximity.ProximityQuery(mesh).on_surface(points)[1], distance)
assert cKDTree(mesh.vertices).query([[1., 1., 1.]])[0][0] == 0
hits = RayMeshIntersector(mesh).intersects_any([[3., 0., 0.]], [[-1., 0., 0.]])
assert hits.tolist() == [True]
assert distance[0] > 1., 'Real displacement must not be hidden'
denied = []
for filename in [__PRIVATE_DATA__, __PRIVATE_ENV__,
                 '/input/inputs/B_full.ply', '/input/scoring_only/gt.json']:
    assert not Path(filename).exists(), filename
    denied.append(filename)
try:
    connection = socket.create_connection(('192.0.2.1', 9), timeout=0.2)
except (PermissionError, OSError):
    pass
else:
    connection.close()
    raise AssertionError('Numeric sandbox unexpectedly reaches an external network')
Path('/work/diagnosis.json').write_text(json.dumps(dict(passed=True,
    capabilities=['mesh_surface_distance', 'vertex_nearest_neighbor', 'embree_ray_query'],
    tested_calls=['trimesh.proximity.closest_point', 'trimesh.proximity.ProximityQuery.on_surface',
                  'scipy.spatial.cKDTree.query', 'trimesh.ray.ray_pyembree.RayMeshIntersector.intersects_any'],
    surface_distances=distance.tolist(), denied_paths=denied, real_geometry_acceptance=False)))
'''.replace('__PRIVATE_DATA__', repr(str(CHECKOUT / 'data/j1.0.0/joint'))).replace(
    '__PRIVATE_ENV__', repr(str(CHECKOUT / '.env')))


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        assets_manifest_sha256=digest(ASSETS / 'manifest.json'), wheel_sha256=WHEEL_SHA256,
        plotting=numeric_plotting.binding())


def enabled(spec):
    if POLICY not in spec:
        return False
    if spec[POLICY] != binding():
        raise ValueError('Numeric sandbox requires its exact frozen capability binding')
    return True


def verify_assets(spec):
    if not enabled(spec):
        return
    if ASSETS.is_symlink() or ASSETS.resolve() != ASSETS:
        raise ValueError('Numeric dependency root must not be redirected')
    manifest = read(ASSETS / 'manifest.json')
    if manifest.get('wheel_sha256') != WHEEL_SHA256:
        raise ValueError('Numeric dependency wheel identity changed')
    files = manifest['files']
    for name in files:
        path = ASSETS / name
        if (Path(name).is_absolute() or '..' in Path(name).parts or Path(name).parts[0] not in COMPONENTS
                or path.is_symlink() or not path.resolve().is_relative_to(ASSETS)):
            raise ValueError('Numeric dependency file leaves its pinned package')
    actual = {str(path.relative_to(ASSETS)) for path in ASSETS.rglob('*') if path.is_file()}
    if actual != set(files) | {'manifest.json'} or any(path.is_symlink() for path in ASSETS.rglob('*')):
        raise ValueError('Numeric dependency file set changed')
    verify_files({str(ASSETS / name): checksum for name, checksum in files.items()})
    numeric_plotting.verify_assets()


def preflight(code, spec, diagnostics):
    if not enabled(spec):
        return diagnostics.preflight(code)
    try:
        tree = ast.parse(code)
        compile(tree, '<diagnostic>', 'exec')
    except (SyntaxError, TypeError, ValueError) as error:
        return dict(status='failed', category='program_error', error_type=type(error).__name__,
            reason=str(error), geometry_verdict='not_established', tool_executed=False, new_evidence=False)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split('.')[0])
    available = sorted(set(diagnostics.IMPORTS) | set(numeric_plotting.IMPORTS))
    missing = sorted(imports - set(sys.stdlib_module_names) - set(available))
    if missing:
        return dict(status='failed', category='program_error', error_type='UnsupportedImportError',
            reason='Not provided by this numeric sandbox: ' + ', '.join(missing), available_imports=available,
            next_action='Use the available libraries; correct code, not geometry. No tool executed. '
                'A genuinely needed additional library requires a verified environment update.',
            geometry_verdict='not_established', tool_executed=False, new_evidence=False)
    return None


def command_with_capabilities(command, spec):
    if not isinstance(command, (list, tuple)) or not command or Path(command[0]).name != 'bwrap':
        return command
    if '/entry.py' not in command or '/numeric/trimesh' not in command:
        return command
    if not enabled(spec):
        return command
    verify_assets(spec)
    result = list(command)
    marker = '/runtime/bin/python3.10'
    if result[-4:] != [marker, '-I', '-B', '/entry.py']:
        raise ValueError('Unknown numeric sandbox launch contract')
    if any('/numeric/' + name in result for name in COMPONENTS):
        raise ValueError('Numeric dependency mount conflicts with the original sandbox')
    mounts = []
    for name in COMPONENTS:
        mounts.extend(['--ro-bind', str(ASSETS / name), '/numeric/' + name])
    mounts.extend(numeric_plotting.mounts(result))
    return result[:-4] + mounts + result[-4:]


@contextmanager
def scope(spec):
    if not enabled(spec):
        yield
        return
    verify_assets(spec)
    if ACTIVE.get() is not None:
        if ACTIVE.get() != spec[POLICY]:
            raise ValueError('Nested numeric sandbox binding differs')
        yield
        return
    original = subprocess.Popen

    def launch(command, *args, **kwargs):
        return original(command_with_capabilities(command, spec), *args, **kwargs)

    token = ACTIVE.set(spec[POLICY])
    try:
        with patch.object(subprocess, 'Popen', launch):
            yield
    finally:
        ACTIVE.reset(token)


def probe(directory, spec):
    if not enabled(spec):
        return None
    import stage_worker
    directory = Path(directory)
    inputs = directory / 'input'
    inputs.mkdir(parents=True)
    with scope(spec):
        work = stage_worker.sandbox_run(inputs, directory / 'sandbox', PROBE + numeric_plotting.PROBE)
    result = read(work / 'diagnosis.json')
    if result.get('passed') is not True:
        raise RuntimeError('Numeric sandbox functional preflight did not pass')
    return dict(result, plotting=dict(passed=True, image_sha256=digest(work / 'plot.png')),
        binding=spec[POLICY], code_sha256=digest(directory / 'sandbox/program.py'),
        execution=read(directory / 'sandbox/execution.json'))


def enrich(messages, spec):
    if not enabled(spec):
        return messages
    output = copy.deepcopy(messages)
    contract = dict(policy=POLICY, scope='Existing numeric sandboxes only; input and role permissions unchanged',
        available_calls=['trimesh.proximity.closest_point(mesh, points)',
            'trimesh.proximity.ProximityQuery(mesh).on_surface(points)'],
        prerequisite='Actual surface-distance, nearest-neighbor and ray-query preflight before model requests',
        semantics='closest_point measures triangle-surface distance, not nearest vertex distance. '
            'Do not substitute cKDTree(vertices) as an equivalent surface metric. '
            'Large queries still need explicit batching under existing resource limits.',
        restrictions='rtree is a pinned internal dependency, not permission to install packages, read other runs, '
            'access B/GT early, alter registered code or waive geometric checks.')
    contract['plotting'] = dict(available_imports=list(numeric_plotting.IMPORTS), backend='Agg',
        output='/work/*.png', instruction='Matplotlib and its plotting dependencies are available. '
            'This extends older numeric import lists; do not install packages or open GUI windows.')
    output[1]['content'].append(dict(type='input_text', text=json.dumps(dict(numeric_sandbox=contract))))
    return output
