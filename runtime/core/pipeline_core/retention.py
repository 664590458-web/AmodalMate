from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from common import HERE, ROLES, digest, object_hash, read, save
from compact_memory_store_v1 import export_library
from compact_memory_runtime_v1 import remove_snapshot_tree
POLICY = 'key_artifacts_retention_v1'
IMAGES = {'.png', '.jpg', '.jpeg', '.webp'}
MESHES = {'.glb', '.ply', '.obj', '.stl', '.npz'}
PRUNE = ('attempts', 'diagnostics', 'regions', 'agents', 'memory', 'transport_recovery')
MARKER = 'storage_archive.json'

def files_under(directory):
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError('Refuse a symlinked storage root')
    for (parent, directories, names) in os.walk(directory, followlinks=False):
        directories[:] = sorted((name for name in directories if not (Path(parent) / name).is_symlink()))
        for name in sorted(names):
            path = Path(parent) / name
            if path.is_file() and (not path.is_symlink()):
                yield path

def allocated(directory):
    (seen, total) = (set(), 0)
    for path in files_under(directory):
        info = path.stat()
        identity = (info.st_dev, info.st_ino)
        if identity not in seen:
            seen.add(identity)
            total += info.st_blocks * 512
    return total

def protected_runs(runs):
    runs = Path(runs).resolve()
    names = {path.name for path in runs.iterdir() if path.is_dir() and (not path.is_symlink())}
    protected = set()
    for name in names:
        path = runs / name / 'state.json'
        if path.exists() and read(path).get('status') in ('active', 'running'):
            protected.add(name)
    pending = list(protected)
    pattern = re.compile(re.escape(str(runs)) + '/([a-zA-Z0-9_\\-]+)(?:/|["\\s])')
    while pending:
        name = pending.pop()
        for path in (runs / name).glob('*.json'):
            if path.is_symlink():
                continue
            text = path.read_text()
            matches = set()
            try:
                document = json.loads(text)
                if isinstance(document, dict):
                    for key in ('source_run', 'source', 'parent_run'):
                        value = document.get(key)
                        if isinstance(value, str):
                            matches.add(Path(value).name)
                    if path.name == 'spec.json':
                        for key in ('imports', 'source_hashes'):
                            matches.update(pattern.findall(json.dumps(document.get(key, {}))))
            except ValueError:
                continue
            for dependency in matches & names - protected:
                protected.add(dependency)
                pending.append(dependency)
    return protected

@contextmanager
def locked_run(run):
    run = Path(run)
    with (run / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def checked_run(run):
    run = Path(run)
    if run.is_symlink() or run.resolve().parent != (HERE / 'runs').resolve():
        raise ValueError('Only an explicit local four-role run can be archived')
    return run.resolve()

def selected_attempts(state):
    current = dict(state.get('current', {}))
    preferred = state.get('preferred_version')
    if preferred:
        version = next((row for row in state.get('versions', []) if row['id'] == preferred), None)
        if version is None or not version.get('eligible'):
            raise ValueError('Preferred assembly version is missing or ineligible')
        current.update({stage: row['id'] for (stage, row) in version.get('basis', {}).get('stages', {}).items()})
        current['assembly'] = version['assembly_attempt']
        current['repair'] = version.get('repair_attempt')
    attempts = {row['id']: row for row in state.get('attempts', [])}
    result = {stage: attempts[identity] for (stage, identity) in current.items() if identity in attempts}
    for stage in ('mm', 'trellis', 'solid', 'cleanup', 'scale'):
        if stage not in result:
            previous = [row for row in attempts.values() if row['stage'] == stage and row['status'] == 'accepted']
            if previous:
                result[stage] = previous[-1]
    return result

def create_plan(run, abandon=False):
    run = checked_run(run)
    if run.name in protected_runs(run.parent):
        raise ValueError('Active run or a source dependency of an active run is protected')
    (state, spec) = (read(run / 'state.json'), read(run / 'spec.json'))
    if state.get('status') != 'complete' and (not abandon):
        raise ValueError('Explicit abandonment is required before pruning an unfinished old run')
    selected = selected_attempts(state)
    result = dict(policy=POLICY, run=str(run), original_status=state['status'], complete=state['status'] == 'complete', explicitly_abandoned=abandon, control_hashes={path.name: digest(path) for path in run.glob('*.json') if path.name != MARKER and (not path.is_symlink())}, artifacts=[], stages={}, prune=[name for name in PRUNE if (run / name).exists()], full_history_replay_available=False)
    seen = set()

    def add(path, category, expected=None):
        if not path.is_file():
            return
        if path.is_symlink() or not path.resolve().is_relative_to(run):
            raise ValueError('Artifact escaped its run')
        relative = str(path.relative_to(run))
        if relative in seen:
            return
        seen.add(relative)
        info = path.stat()
        result['artifacts'].append(dict(source=relative, destination=category + '/' + path.name, category=category.split('/')[0], bytes=info.st_size, expected_sha256=expected))
    for stage in ('mm', 'trellis', 'solid', 'repair', 'assembly'):
        actual = stage
        if stage == 'solid' and stage not in selected:
            actual = next((name for name in ('scale', 'cleanup', 'trellis') if name in selected), stage)
        attempt = selected.get(actual)
        if not attempt:
            continue
        root = run / 'attempts' / attempt['id'] / 'workspace/cases' / spec['case_id']
        result['stages'][stage] = dict(attempt=attempt['id'], source_stage=actual, status=attempt['status'], receipt=attempt.get('receipt'), review=attempt.get('review'))
        hashes = attempt.get('files', {})
        for path in files_under(root / 'inspection'):
            if path.suffix.lower() in IMAGES:
                relative = str(path.relative_to(root))
                add(path, stage + '/views/' + str(path.parent.relative_to(root / 'inspection')), hashes.get(relative))
        prefixes = dict(mm=['outputs/mm'], trellis=['outputs/G4'], solid=['models', 'outputs/solid_repair_final', 'outputs/solid_repair_v2', 'outputs/solid_repair', 'outputs/official_geometry_standard', 'outputs/scale_then_axis_v1'], repair=['outputs/stage_repair'], assembly=['outputs/stage_assembly'])
        for prefix in prefixes[stage]:
            for path in files_under(root / prefix):
                relative = str(path.relative_to(root))
                if path.suffix.lower() in IMAGES or path.suffix.lower() in MESHES or path.suffix in ('.json', '.txt', '.py'):
                    if any((word in path.name for word in ('checkpoint', 'search_progress', 'decoded_before'))):
                        continue
                    if stage == 'solid' and prefix != 'models' and (path.suffix.lower() in MESHES):
                        if prefix != 'outputs/solid_repair_final' and (root / 'outputs/solid_repair_final/raw.npz').exists():
                            continue
                    add(path, stage + '/' + str(path.parent.relative_to(root)), hashes.get(relative))
        for name in ('inspection/receipt.json', 'inspection/authored_acceptance.json'):
            path = root / name
            add(path, stage + '/checks', hashes.get(name))
    for role in ROLES:
        for name in ('api_ledger.json', 'resource_usage.json'):
            add(run / 'agents' / role / name, 'usage/' + role)
    destinations = [row['destination'] for row in result['artifacts']]
    if len(destinations) != len(set(destinations)):
        raise ValueError('Two different artifacts would collide in the delivery bundle')
    if result['complete']:
        for (category, suffixes) in [('mm', IMAGES), ('trellis', MESHES), ('solid', MESHES), ('assembly', {'.glb'})]:
            if not any((row['category'] == category and Path(row['source']).suffix.lower() in suffixes for row in result['artifacts'])):
                raise ValueError('Missing required completed-run delivery: ' + category)
        if not any((row['category'] == 'assembly' and Path(row['source']).name == 'assembly.glb' for row in result['artifacts'])):
            raise ValueError('Missing required selected assembly.glb')
        if not any((row['category'] == 'mm' and '/outputs/mm/' in row['source'] and (Path(row['source']).name in ('A_completed.png', 'A_completed_rgba.png', 'output_native.png')) for row in result['artifacts'])):
            raise ValueError('Missing MM-generated completion image')
        for category in ('trellis', 'solid', 'assembly'):
            if not any((row['category'] == category and Path(row['source']).suffix.lower() in IMAGES for row in result['artifacts'])):
                raise ValueError('Missing stage preview: ' + category)
    result['prune_allocated_bytes'] = sum((allocated(run / name) for name in result['prune']))
    result['retained_logical_bytes'] = sum((row['bytes'] for row in result['artifacts']))
    result['plan_hash'] = object_hash(result)
    return result

def verify_controls(run, plan):
    for (name, checksum) in plan['control_hashes'].items():
        if digest(run / name) != checksum:
            raise ValueError('Run changed since archive plan: ' + name)

def verify_delivery(run, manifest):
    return _verify_bundle(run / 'delivery', manifest)

def _verify_bundle(root, manifest):
    for row in manifest['files']:
        path = root / row['path']
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or digest(path) != row['sha256']:
            raise ValueError('Delivery is missing or changed: ' + row['path'])
    return len(manifest['files'])

def portable_models(root):
    import numpy as np
    import trimesh
    converted = []
    for category in ('trellis', 'solid', 'repair'):
        folder = root / category
        paths = list(files_under(folder))
        if any((path.suffix == '.glb' for path in paths)):
            continue
        candidates = [path for path in paths if path.suffix in ('.npz', '.ply', '.obj', '.stl')]
        if not candidates:
            continue
        candidates.sort(key=lambda path: ('solid_repair_final' not in path.parts, path.name not in ('raw.npz', 'repaired.npz', 'A_repaired.ply'), str(path)))
        source = candidates[0]
        if source.suffix == '.npz':
            with np.load(source, allow_pickle=False) as data:
                mesh = trimesh.Trimesh(vertices=data['vertices'], faces=data['faces'], process=False)
        else:
            mesh = trimesh.load(source, process=False, force='mesh')
        if not len(mesh.vertices) or not len(mesh.faces) or (not np.isfinite(mesh.vertices).all()):
            raise ValueError('Cannot deliver an empty or non-finite mesh')
        target = folder / 'model_native_coordinates.glb'
        temporary = folder / 'model_native_coordinates.glb.tmp'
        temporary.write_bytes(mesh.export(file_type='glb'))
        restored = trimesh.load(temporary, file_type='glb', process=False, force='mesh')
        if not np.array_equal(mesh.faces, restored.faces) or not np.allclose(mesh.vertices, restored.vertices, rtol=2e-07, atol=1e-09):
            temporary.unlink()
            raise ValueError('Portable GLB does not preserve source mesh within float32 export precision')
        temporary.replace(target)
        converted.append(dict(source=str(source.relative_to(root)), source_sha256=digest(source), output=str(target.relative_to(root)), output_sha256=digest(target), operation='format_export_only', coordinate_space='unchanged_source_coordinates', metric_scale_applied=False, source_native_data_preserved=True))
    if converted:
        save(root / 'portable_models.json', dict(models=converted, regeneration=False, geometric_repair=False))
    return converted

def materialize(run, plan, *, destination=None):
    root = run / 'delivery' if destination is None else destination
    verify_controls(run, plan)
    for row in plan['artifacts']:
        source = run / row['source']
        checksum = digest(source)
        if row['expected_sha256'] and row['expected_sha256'] != checksum:
            raise ValueError('Selected artifact differs from recorded evidence: ' + row['source'])
        target = root / row['destination']
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError('Delivery target escaped its bundle')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.is_symlink() or digest(target) != checksum:
                raise ValueError('Existing delivery artifact differs')
        else:
            if destination is None:
                os.link(source, target)  # The compaction path prunes its source after verification.
            else:
                shutil.copyfile(source, target)  # Retained debug files must not alias the bundle.
                if digest(target) != checksum:
                    raise ValueError('Selected artifact changed during copy: ' + row['source'])
    portable_models(root)
    if (run / 'memory').exists():
        export_library(run / 'memory', root / 'experience')
    save(root / 'summary.json', dict(policy=POLICY, original_status=plan['original_status'], complete=plan['complete'], stages=plan['stages'], selected_version=read(run / 'state.json').get('preferred_version'), stop_reason=read(run / 'state.json').get('stop_reason'), assessment_not_upgraded=True, full_history_replay_available=False, independent_role_experience=True))
    files = [dict(path=str(path.relative_to(root)), sha256=digest(path), bytes=path.stat().st_size) for path in files_under(root) if path != root / 'manifest.json']
    manifest = dict(policy=POLICY, run_name=run.name, files=files, retained_artifacts=plan['artifacts'], original_status=plan['original_status'])
    save(root / 'manifest.json', manifest)
    _verify_bundle(root, manifest)
    return manifest


def deliver(run, *, already_locked=False):
    """Deliver every completed case. Only the compact mode may prune debug workspaces."""
    run = checked_run(run)
    if not already_locked:
        with locked_run(run):
            return deliver(run, already_locked=True)
    if not read(run / 'spec.json')['key_delivery_v1']['keep_debug']:
        return compact(run, already_locked=True)
    if read(run / 'state.json')['status'] != 'complete':
        raise ValueError('Cannot deliver an incomplete debug run')
    plan = create_plan(run)
    bundle = run / 'delivery'
    if bundle.is_symlink():
        raise ValueError('Refuse linked delivery directory')
    if bundle.exists():
        manifest_path = bundle / 'manifest.json'
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError('Existing delivery has no regular manifest; refusing to overwrite')
        manifest = read(manifest_path)
        if (manifest.get('run_name') != run.name or manifest.get('policy') != POLICY or
                manifest.get('original_status') != 'complete' or
                manifest.get('retained_artifacts') != plan['artifacts']):
            raise ValueError('Existing delivery does not match the selected artifacts')
        expected = {Path(row['destination']).as_posix(): row['expected_sha256'] for row in plan['artifacts']}
        inventory = {row['path']: row['sha256'] for row in manifest['files']}
        if not expected.keys() <= inventory.keys() or any(h and inventory[k] != h for k, h in expected.items()):
            raise ValueError('Existing manifest omits or substitutes a selected artifact')
        verify_delivery(run, manifest)
        return manifest
    with tempfile.TemporaryDirectory(prefix='.delivery-', dir=run) as temporary:
        stage = Path(temporary) / 'bundle'
        manifest = materialize(run, plan, destination=stage)
        verify_controls(run, plan)
        stage.rename(bundle)
    return manifest


def compact(run, abandon=False, already_locked=False):
    run = checked_run(run)
    if not already_locked:
        with locked_run(run):
            return compact(run, abandon, already_locked=True)
    if run.name in protected_runs(run.parent):
        raise ValueError('Active run/source cannot be compacted')
    marker = read(run / MARKER) if (run / MARKER).exists() else None
    if marker and marker['status'] == 'compacted':
        verify_delivery(run, read(run / 'delivery/manifest.json'))
        return marker
    if marker and marker['status'] == 'ready_to_prune':
        plan = marker['plan']
        verify_controls(run, plan)
        verify_delivery(run, read(run / 'delivery/manifest.json'))
    else:
        plan = create_plan(run, abandon)
        materialize(run, plan)
        marker = dict(status='ready_to_prune', plan=plan, before_allocated_bytes=allocated(run))
        save(run / MARKER, marker)
    verify_controls(run, plan)
    for name in plan['prune']:
        if name not in PRUNE:
            raise ValueError('Prune root is not allowlisted')
        path = run / name
        if path.is_symlink():
            raise ValueError('Refuse to prune a symlink root')
        if path.exists():
            remove_snapshot_tree(path)
    for row in plan['artifacts']:
        if row['category'] == 'usage':
            target = run / row['source']
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(run / 'delivery' / row['destination'], target)
    manifest = read(run / 'delivery/manifest.json')
    verified = verify_delivery(run, manifest)
    verify_controls(run, plan)
    marker.update(status='compacted', after_allocated_bytes=allocated(run), verified_files=verified, original_runtime_not_resumable=True, key_artifacts_preserved=True)
    marker['released_bytes'] = max(0, marker['before_allocated_bytes'] - marker['after_allocated_bytes'])
    save(run / MARKER, marker)
    return marker
