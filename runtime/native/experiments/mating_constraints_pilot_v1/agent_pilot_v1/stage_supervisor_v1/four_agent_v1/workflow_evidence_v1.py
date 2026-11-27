import copy
from pathlib import Path

from common import OWNERS, object_hash, read, verify
from evidence_dependencies_v1 import b_basis
from interface_access import b_available
import task_card
from evidence_delivery_repair_v1 import resolve_image as original_resolve_image


def inspect_b(backend, role, run_original):
    state = backend.state
    if role != 'assembly' or state.role() != role or not b_available(state, role) or state.data['pending']:
        raise PermissionError('B inspection retains the existing role and handoff gates')
    basis = b_basis(state)
    verify(state.directory / 'input_B', read(state.directory / 'inputs.json')['B'])
    for prior in reversed(state.data['diagnostics']):
        if (prior.get('dependency_basis') != basis or prior.get('owner') != role
                or prior.get('status') != 'completed' or not prior.get('independently_verified')):
            continue
        root = Path(prior['root'])
        if root != root.resolve() or not root.is_relative_to(state.directory / 'diagnostics'):
            raise PermissionError('B evidence escaped this run')
        try:
            verify(root, prior['dependency_artifacts'])
            if read(root / 'B_diagnosis.json') != prior['findings'] or object_hash(prior['findings']) != prior['result_hash']:
                raise ValueError('B diagnostic content changed')
        except (OSError, ValueError, KeyError) as error:
            prior.update(status='invalidated', reuse_invalidated=str(error)[:500])
            state.commit()
            continue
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
        from common import manifest
        if b_basis(state) != basis:
            raise ValueError('B input changed during inspection')
        record = next(row for row in state.data['diagnostics'] if row['id'] == result['id'])
        root = Path(record['root'])
        artifacts = {name: checksum for name, checksum in manifest(root).items()
            if name == 'B_diagnosis.json' or name.startswith('B_inspection/')}
        if 'B_diagnosis.json' not in artifacts or not any(name.startswith('B_inspection/') for name in artifacts):
            raise ValueError('B inspection requires measurements and original views')
        record.update(dependency_basis=basis, dependency_artifacts=artifacts)
        state.commit()
        result.update(dependency_basis=basis, dependency_artifacts=artifacts)
    return result


def prepare_card(state, role, proposal):
    if not isinstance(proposal, dict):
        raise ValueError('An advisory task card must be an object')
    proposal = copy.deepcopy(proposal)
    absent = proposal.get('obstacle') is None or proposal.get('obstacle') == ''
    if absent:
        proposal['obstacle'] = 'No obstacle reported; this is not a safety or geometry certification.'
    result = task_card.prepare(state, role, proposal)
    if absent:
        result['content']['obstacle'] = None
    return result


def resolve_image(state, diagnostic, name):
    source_id = diagnostic.get('dependency_reuse_of')
    if source_id and diagnostic.get('dependency_basis', {}).get('kind') == 'trusted_B_local_inspection':
        source = next((row for row in state.data['diagnostics'] if row['id'] == source_id), None)
        if (not source or source.get('owner') != 'assembly' or source.get('status') != 'completed'
                or source.get('dependency_basis') != diagnostic['dependency_basis']
                or source.get('dependency_artifacts') != diagnostic.get('dependency_artifacts')):
            raise PermissionError('Rebound B image no longer matches its canonical inspected source')
        return original_resolve_image(state, source, name)
    return original_resolve_image(state, diagnostic, name)


def compact_safe(state, original, identities=None, dry_run=False):
    if any(row.get('status') in ('started', 'uncertain') for row in state.data.get('transactions', [])):
        return dict(status='deferred_until_committed_boundary', removed_files=0, released_bytes=0)
    if any(row.get('status') == 'running' for row in state.data.get('diagnostics', [])):
        return dict(status='deferred_running_diagnostic', removed_files=0, released_bytes=0)
    return original(state, identities=identities, dry_run=dry_run)


def forwardable(state, recipient):
    permitted = {}
    for identity, entry in task_card.evidence(state).items():
        if entry['kind'] == 'diagnostic':
            record = next(row for row in state.data['diagnostics'] if row['id'] == identity)
            if recipient in ('mm', 'trellis') and record.get('B_available'):
                continue
            if recipient == 'mm' and record.get('owner') != 'mm':
                continue
            permitted[identity] = entry
        elif entry['kind'] == 'attempt':
            owner = OWNERS.get(entry['stage'])
            if recipient == 'mm' and owner != 'mm' or recipient == 'trellis' and owner == 'assembly':
                continue
            permitted[identity] = entry
    return permitted


def forward(controller, recipient, identities):
    allowed = forwardable(controller.state, recipient)
    if (not isinstance(identities, list) or len(identities) > 5 or len(set(identities)) != len(identities)
            or not set(identities) <= set(allowed)):
        raise ValueError('Use at most five current authorized references for %s: %s' % (recipient, ', '.join(allowed)))
    diagnostic_ids = [identity for identity in identities if allowed[identity]['kind'] == 'diagnostic']
    artifacts = [dict(id=identity, source_scope=controller.state.scope(), **allowed[identity])
        for identity in identities if allowed[identity]['kind'] == 'attempt']
    controller.state.data.setdefault('forwarded_artifacts', {})[recipient] = artifacts
    return diagnostic_ids


def artifact_guidance(state, role):
    current = forwardable(state, role)
    return [dict(row, current=row['id'] in current
        and current[row['id']].get('artifact_hash') == row.get('artifact_hash'),
        reference_only=True, geometry_acceptance=False)
        for row in state.data.get('forwarded_artifacts', {}).get(role, [])]
