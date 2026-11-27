from pathlib import Path

from common import digest, manifest, object_hash, read, save, verify


def regular(root, names, boundary):
    if not root.is_absolute() or root != root.resolve() or not root.is_relative_to(boundary.resolve()):
        raise PermissionError('Trusted diagnostic path leaves its canonical run')
    for name in names:
        path = root / name
        if not path.resolve().is_relative_to(root) or any(
                parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root)):
            raise PermissionError('Trusted diagnostic contains a path alias')
        if not path.is_file():
            raise ValueError('Trusted diagnostic artifact is missing: ' + name)


def export_trial(backend, record, require_current):
    state = backend.state
    if record.get('status') != 'completed' or not record.get('independently_verified'):
        raise ValueError('Only completed independently measured diagnostics are exportable')
    root = Path(record['root'])
    basis = record.get('dependency_basis') or record.get('assembly_bundle_basis')
    is_b = basis.get('kind') == 'trusted_B_local_inspection'
    filename = 'B_diagnosis.json' if is_b else 'diagnosis.json'
    artifacts = record.get('dependency_artifacts') if is_b else record.get('assembly_bundle_artifacts')
    if not artifacts or filename not in artifacts:
        raise ValueError('Trusted diagnostic lacks its frozen findings')
    regular(root, artifacts, state.directory / 'diagnostics')
    verify(root, artifacts)
    if read(root / filename) != record['findings'] or object_hash(record['findings']) != record['result_hash']:
        raise ValueError('Trusted diagnostic findings changed')
    if require_current:
        if basis['frozen_code'] != object_hash(read(state.directory / 'release.json')['files']):
            raise ValueError('Trusted diagnostic code binding changed')
        verify(state.directory / 'input_B', basis['B_files'])
        if manifest(state.directory / 'input_B') != basis['B_files']:
            raise ValueError('Trusted diagnostic B input set changed')
        if not is_b:
            source = backend.latest_root(state.next_stage())
            source_path = 'outputs/stage_repair/repaired.npz' if basis['parameters']['use_repaired'] else 'outputs/solid_repair_final/raw.npz'
            candidates = source / 'outputs/agent_frozen/candidates.json'
            if (digest(source / source_path) != basis['A_sha256']
                    or digest(source / 'outputs/scale_then_axis_v1/observation/scale_only.json') != basis['scale_sha256']
                    or (digest(candidates) if candidates.exists() else None) != basis['candidates_sha256']):
                raise ValueError('Trusted diagnostic geometry binding changed')
            if basis.get('A_files'):
                verify(state.directory / 'input_A', basis['A_files'])
    directory = state.directory / 'diagnostics' / record['id'] / 'trusted_trial'
    payload = dict(schema='trusted_diagnostic_trial_v1', source=record['id'], result_hash=record['result_hash'],
        source_artifacts=artifacts, basis=basis, has_agent_program=False, geometry_acceptance=False)
    if directory.exists():
        regular(directory, ('work/diagnosis.json', 'work/provenance.json'), state.directory / 'diagnostics')
        if read(directory / 'work/diagnosis.json') != record['findings'] or read(directory / 'work/provenance.json') != payload:
            raise ValueError('Trusted diagnostic export changed')
    else:
        save(directory / 'work/diagnosis.json', record['findings'])
        save(directory / 'work/provenance.json', payload)
    if set(manifest(directory)) != {'work/diagnosis.json', 'work/provenance.json'} or any(
            path.is_symlink() for path in directory.rglob('*')):
        raise ValueError('Unexpected trusted diagnostic export artifacts')
    return record, directory, manifest(directory)
