from pathlib import Path
import shutil

import numpy as np
import trimesh

from common import digest, read, save, verify


def validate_geometry(raw, model):
    before = {str(path): digest(path) for path in (raw, model)}
    with np.load(raw, allow_pickle=False) as arrays:
        mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    counts = np.bincount(mesh.edges_unique_inverse)
    topology = dict(vertices=len(mesh.vertices), faces=len(mesh.faces), boundary_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()), watertight=bool(mesh.is_watertight),
        winding_consistent=bool(mesh.is_winding_consistent), is_volume=bool(mesh.is_volume))
    zero_faces = int((mesh.area_faces == 0).sum())
    loaded = trimesh.load(model, force='mesh', process=False)
    exported_zero_faces = int((loaded.area_faces == 0).sum())
    if not mesh.is_volume or zero_faces or not loaded.is_volume or exported_zero_faces:
        raise ValueError('Preserved mesh/export failed the original closed-volume checks')
    box = trimesh.creation.box(extents=loaded.extents * 4)
    axis = int(np.argmax(loaded.extents))
    center = loaded.bounds.mean(0)
    center[axis] += box.extents[axis] / 2
    box.apply_translation(center)
    cut = trimesh.boolean.difference([loaded, box], engine='manifold')
    removed = trimesh.boolean.intersection([loaded, box], engine='manifold')
    error = abs(cut.volume + removed.volume - loaded.volume) / loaded.volume
    if not cut.is_volume or not removed.is_volume or error >= 1e-4:
        raise ValueError('Preserved export failed the original Boolean validity/volume balance checks')
    if any(digest(path) != checksum for path, checksum in before.items()):
        raise ValueError('Preserved geometry changed during validation')
    return dict(after=topology, exact_zero_area_faces=zero_faces, GLB_exact_zero_area_faces=exported_zero_faces,
        boolean_test=dict(difference_valid=bool(cut.is_volume), intersection_valid=bool(removed.is_volume),
            relative_volume_balance_error=float(error)), source_hashes=before, model_sha256=digest(model))


def finish_preserved(settings):
    directory, root = Path(settings['run_directory']), Path(settings['root'])
    binding = settings['preserved_solid_source']
    source = directory / 'attempts' / binding['attempt_id'] / 'workspace/cases' / read(directory / 'spec.json')['case_id']
    if str(source) != binding['source_root'] or source.resolve() != source or source == root:
        raise PermissionError('Preserved source must be the recorded original attempt, not another workspace')
    attempt = next(row for row in read(directory / 'state.json')['attempts'] if row['id'] == binding['attempt_id'])
    if attempt['stage'] != 'solid' or attempt['status'] not in ('rejected', 'awaiting_review'):
        raise ValueError('Only a previously rejected solid can receive interrupted-check recovery')
    names = ('failure.json', 'outputs/solid_repair_final/raw.npz', 'models/A_solid_repaired_final.glb',
        'outputs/solid_repair_v2/repair.json')
    if binding.get('resource_recovery'):
        from resource_validation_recovery_v1 import solid_source
        from state import State
        confirmed = solid_source(State(directory), attempt)
        if confirmed != binding:
            raise ValueError('Preserved resource recovery no longer matches its failed worker and artifacts')
        names = tuple(binding['files'])
    expected = {name: attempt['files'][name] for name in names}
    if binding['files'] != expected:
        raise ValueError('Preserved source hashes differ from the historical attempt')
    verify(source, expected)
    failure = read(source / 'failure.json')
    if not binding.get('resource_recovery') and (failure.get('error_type') != 'ModuleNotFoundError' or 'manifold3d' not in failure.get('reason', '')):
        raise ValueError('This is not an interrupted manifold dependency check')
    raw = root / 'outputs/solid_repair_final/raw.npz'
    if digest(raw) != expected['outputs/solid_repair_final/raw.npz']:
        raise ValueError('Reinspection changed the preserved mesh')
    model = root / 'models/A_solid_repaired_final.glb'
    model.parent.mkdir(exist_ok=True)
    if not model.exists():
        shutil.copyfile(source / 'models/A_solid_repaired_final.glb', model)
    if digest(model) != expected['models/A_solid_repaired_final.glb']:
        raise ValueError('Reinspection changed the preserved exported model')
    result = validate_geometry(raw, model)
    info_path = 'outputs/solid_repair_final/repair.json' if binding.get('compaction_interrupted_original_retained') else 'outputs/solid_repair_v2/repair.json'
    info = read(source / info_path)
    info.update({key: value for key, value in result.items() if key != 'source_hashes'})
    info.update(status='final_candidate_pending_geometry_validation', source_variant='solid_repair_v2',
        method=info['method'] + '; preserved final extraction, interrupted Boolean checks completed without geometry edits')
    output = root / 'outputs/solid_repair_final'
    save(output / 'repair.json', info)
    save(output / 'frozen_repair.json', dict(files={name: digest(output / name) for name in ('raw.npz', 'repair.json')}))
    save(root / 'runtime_preserved_validation.json', dict(result, source_attempt=binding['attempt_id'],
        geometry_changed=False, acceptance='Independent solid inspection and specialist/global review still required'))
    if binding.get('resource_recovery'):
        save(root / 'worker_result.json', dict(completed=True, result=dict(stage='solid',
            preserved_validation_completed=True, source_attempt=binding['attempt_id'], geometry_changed=False,
            generation_replayed=False, geometry_accepted=False)))
