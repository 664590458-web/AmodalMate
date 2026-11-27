from common import OUTPUTS, OWNERS, copy_tree, manifest, save, verify
from interface_access import ASSEMBLY_STAGES, b_available


def inventory(state, role):
    return [dict(id=row['id'], stage=row['stage'], status=row['status'], artifact_hash=row.get('artifact_hash'),
        purpose='Historical diagnosis only; not current stage acceptance',
        sandbox_path='/input/history/' + row['id'])
        for row in state.data['attempts'] if OWNERS[row['stage']] == role and row.get('files')]


def sources(backend, role, identities):
    identities = identities or []
    if not isinstance(identities, list) or len(identities) > 8 or len(set(identities)) != len(identities):
        raise ValueError('Request at most eight distinct historical attempt ids')
    state = backend.state
    result = []
    for identity in identities:
        attempt = next((row for row in state.data['attempts'] if row['id'] == identity), None)
        if not attempt or OWNERS[attempt['stage']] != role or attempt['owner'] != role:
            raise PermissionError('Historical audit is restricted to own-role attempts')
        if attempt['status'] == 'running' or not attempt.get('files'):
            raise ValueError('Historical attempt is not frozen')
        if attempt['stage'] in ASSEMBLY_STAGES and not b_available(state, role):
            raise PermissionError('B-informed history requires the assembly stage after accepted solid handoff')
        source = backend.root(attempt)
        verify(source, attempt['files'])
        result.append((attempt, source))
    return result


def copy_history(root, selected):
    records = []
    for attempt, source in selected:
        destination = root / 'history' / attempt['id']
        for name in OUTPUTS[attempt['stage']]:
            path = source / 'outputs' / name
            if path.exists():
                copy_tree(path, destination / 'outputs' / name)
        checksums = manifest(destination)
        record = dict(id=attempt['id'], owner=attempt['owner'], stage=attempt['stage'],
            original_status=attempt['status'], artifact_hash=attempt['artifact_hash'],
            current_acceptance=False, historical_diagnosis_only=True, input_B_not_copied=True,
            source_files={str((destination / name).relative_to(root)): checksum for name, checksum in checksums.items()})
        save(destination / 'provenance.json', record)
        records.append(record)
    return records
