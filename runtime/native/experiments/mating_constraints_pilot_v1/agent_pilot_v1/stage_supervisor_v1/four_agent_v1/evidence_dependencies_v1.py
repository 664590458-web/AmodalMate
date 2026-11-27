import copy
from pathlib import Path

from common import manifest, object_hash, read, verify
from interface_access import b_available


def b_basis(state):
    return dict(kind='trusted_B_local_inspection', owner='assembly', attachment_type=state.spec['attachment_type'],
        B_files=manifest(state.directory / 'input_B'),
        frozen_code=object_hash(read(state.directory / 'release.json')['files']))


def inspect_b(backend, role, run_original):
    state = backend.state
    if role != 'assembly' or state.role() != role or not b_available(state, role) or state.data['pending']:
        raise PermissionError('B reuse retains the active assembly role and accepted solid handoff gates')
    basis = b_basis(state)
    for prior in reversed(state.data['diagnostics']):
        if (prior.get('dependency_basis') != basis or prior.get('owner') != role
                or prior.get('status') != 'completed' or not prior.get('independently_verified')):
            continue
        root = Path(prior['root'])
        if not root.resolve().is_relative_to((state.directory / 'diagnostics').resolve()):
            raise ValueError('B evidence must stay in its original diagnostic workspace')
        verify(root, prior['dependency_artifacts'])
        verify(root / 'inputs', basis['B_files'])
        if read(root / 'B_diagnosis.json') != prior['findings'] or object_hash(prior['findings']) != prior['result_hash']:
            raise ValueError('B evidence payload changed')
        if prior['scope'] == state.scope():
            return dict(prior, cached=True, new_evidence=False, new_information=False)
        rebound = copy.deepcopy(prior)
        rebound.update(id='diagnostic_%03d' % len(state.data['diagnostics']), scope=state.scope(),
            stage=state.next_stage(), signature=object_hash([role, state.scope(), 'inspect_b', None, None, None]),
            dependency_reuse_of=prior.get('dependency_reuse_of', prior['id']))
        state.data['diagnostics'].append(rebound)
        state.commit()
        return dict(rebound, cached=True, new_evidence=False, new_information=False)
    result = run_original()
    if result.get('status') == 'completed' and result.get('independently_verified'):
        if b_basis(state) != basis:
            raise ValueError('B inputs or frozen code changed during inspection')
        record = next(row for row in state.data['diagnostics'] if row['id'] == result['id'])
        root = Path(record['root'])
        artifacts = {name: checksum for name, checksum in manifest(root).items()
            if name == 'B_diagnosis.json' or name.startswith('B_inspection/')}
        if 'B_diagnosis.json' not in artifacts or not any(name.startswith('B_inspection/') for name in artifacts):
            raise ValueError('Trusted B evidence must retain measurements and original views')
        verify(root / 'inputs', basis['B_files'])
        record.update(dependency_basis=basis, dependency_artifacts=artifacts)
        state.commit()
        result.update(dependency_basis=basis, dependency_artifacts=artifacts)
    return result
