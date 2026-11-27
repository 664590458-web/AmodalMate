import ast
import json
from pathlib import Path
import sys

from common import digest, object_hash, read, save


MAX_BYTES = 4 * 1024 * 1024
MAX_INLINE = 16000
IMPORTS = ('numpy', 'scipy', 'trimesh', 'networkx', 'PIL', 'packaging', 'manifold3d', 'embreex',
    'shapely', 'v1_measurements')


def geometry_basis(state):
    return object_hash({stage: None if not identity else {
        'id': identity, 'artifact_hash': (state.latest(stage) or {}).get('artifact_hash'),
        'unusable': (state.latest(stage) or {}).get('status') in ('running', 'invalidated')}
        for stage, identity in state.data.get('current', {}).items()})


def current_trial(state, record, role):
    if record.get('owner') != role or record.get('status') != 'completed':
        return False
    if record.get('scope') == state.scope():
        return True
    return bool('workflow_convergence_v1' in getattr(state, 'spec', {}) and record.get('geometry_basis')
        and record['geometry_basis'] == geometry_basis(state))


def reusable_trials(state, role):
    return [row['id'] for row in state.data.get('diagnostics', []) if current_trial(state, row, role)]


def solid_audit_required(state):
    if 'workflow_convergence_v1' not in state.spec:
        return False
    current = state.latest('solid') or {}
    if (current.get('status') not in ('awaiting_review', 'rejected')
            or current.get('receipt', {}).get('hard_pass') is not True):
        return False
    return sum(row.get('stage') == 'solid' and row.get('receipt', {}).get('hard_pass') is True
        and row.get('review', {}).get('verdicts', {}).get('material_structure') is False
        for row in state.data.get('attempts', [])) >= 2


def rereview_option(state, role):
    result = dict(available=False, evidence_ids=[], geometry_changed=False, automatic_acceptance=False)
    if ('workflow_convergence_v1' not in state.spec or role != 'trellis'
            or state.next_stage() != 'solid' or state.data.get('pending') or state.data.get('consultation')):
        return result
    attempt = state.latest('solid') or {}
    if attempt.get('status') != 'rejected' or attempt.get('receipt', {}).get('hard_pass') is not True:
        return result
    current = [row for row in state.data.get('diagnostics', []) if current_trial(state, row, role)
        and not row.get('dependency_reuse_of') and not row.get('cached')]
    seen = attempt.get('review', {}).get('diagnostics_seen')
    if seen is None:
        transactions = state.data.get('transactions', [])
        reviews = [index for index, row in enumerate(transactions) if row.get('status') == 'completed'
            and row.get('action') == 'review_stage' and row.get('arguments', {}).get('stage') == 'solid'
            and row.get('arguments', {}).get('token') == attempt.get('artifact_hash')]
        if not reviews:
            return result
        produced = {row.get('result', {}).get('id') for row in transactions[reviews[-1] + 1:]
            if row.get('status') == 'completed' and row.get('action') in ('diagnose', 'render_views')
            and not row.get('result', {}).get('cached')}
        current = [row for row in current if row['id'] in produced]
    else:
        current = [row for row in current if row['id'] not in seen]
    result.update(available=bool(current), evidence_ids=[row['id'] for row in current],
        attempt=attempt.get('id'), token=attempt.get('artifact_hash'),
        instruction='Review this unchanged artifact with new current evidence; no new mesh is required. '
            'Local target removal alone does not certify all principal openings.')
    return result


def validate_solid_review(state, role, evidence_ids, audit, passed):
    attempt = state.latest('solid')
    rereview = attempt['status'] == 'rejected'
    allowed = set(reusable_trials(state, role))
    if evidence_ids is not None:
        if (not isinstance(evidence_ids, list) or not evidence_ids or len(evidence_ids) > 8
                or any(not isinstance(identity, str) for identity in evidence_ids)
                or len(set(evidence_ids)) != len(evidence_ids) or not set(evidence_ids).issubset(allowed)):
            raise ValueError('review_evidence_ids must cite distinct completed own-role current diagnostics')
    if rereview:
        option = rereview_option(state, role)
        if not option['available'] or not set(evidence_ids or []).intersection(option['evidence_ids']):
            raise ValueError('Re-review needs new current diagnostic evidence since the previous verdict; do not rebuild the mesh')
    if audit is None:
        if solid_audit_required(state) or rereview:
            raise ValueError('Repeated solid review needs solid_audit with principal-opening coverage and located residual issues')
        if evidence_ids:
            from preparation_backend_v1 import Backend
            for identity in evidence_ids:
                Backend(state).diagnostic_trial(role, identity, require_current=True)
        return
    if not isinstance(audit, dict) or set(audit) != {'coverage', 'global_integrity', 'regions'}:
        raise ValueError('solid_audit requires coverage, global_integrity and regions')
    if any(not isinstance(audit[key], str) or not audit[key].strip() for key in ('coverage', 'global_integrity')):
        raise ValueError('State the inspected principal openings, limitations and global preservation evidence')
    regions = audit['regions']
    if not isinstance(regions, list) or not 1 <= len(regions) <= 24:
        raise ValueError('solid_audit.regions must contain 1..24 named regions')
    names = set()
    referenced = set(evidence_ids or [])
    for region in regions:
        if not isinstance(region, dict) or set(region) != {'id', 'location', 'status', 'evidence_ids', 'resolution_check'}:
            raise ValueError('Each region requires id, location, status, evidence_ids and resolution_check')
        if any(not isinstance(region[key], str) or not region[key].strip()
                for key in ('id', 'location', 'resolution_check')):
            raise ValueError('Locate each issue and state a concrete resolution test or acceptance rationale')
        if region['id'] in names:
            raise ValueError('Region ids must be distinct')
        names.add(region['id'])
        if region['status'] not in ('resolved', 'acceptable_detail', 'confirmed_defect', 'uncertain'):
            raise ValueError('Unknown solid region status')
        if passed and region['status'] in ('confirmed_defect', 'uncertain'):
            raise ValueError('Unresolved principal material defects cannot be approved by a solid review')
        identities = region['evidence_ids']
        if (not isinstance(identities, list) or not identities
                or any(not isinstance(identity, str) for identity in identities)
                or not set(identities).issubset(allowed | {attempt['id']})):
            raise ValueError('Region evidence must reference the current solid or completed own-role current diagnostics')
        referenced.update(set(identities) & allowed)
    from preparation_backend_v1 import Backend
    backend = Backend(state)
    for identity in sorted(referenced):
        backend.diagnostic_trial(role, identity, require_current=True)


def validate_solid_rework(state, stage, operation, plan):
    if stage != 'solid' or operation not in ('novel', 'known') or not solid_audit_required(state):
        return
    current = state.latest(stage) or {}
    audit = current.get('review', {}).get('solid_audit') or {}
    defects = [row for row in audit.get('regions', []) if row['status'] == 'confirmed_defect']
    references = set((plan or {}).get('evidence_ids', []))
    if not defects or not any(references.intersection(row['evidence_ids']) for row in defects):
        raise ValueError('Before another solid cut, audit/re-review the current artifact and locate a confirmed defect. '
            'A request for missing evidence or surface roughness alone does not authorize a new geometry edit.')


def bound_signature(state, signature):
    return object_hash([signature, digest(state.directory / 'release.json'), digest(state.directory / 'inputs.json')])


def preflight(code):
    try:
        tree = ast.parse(code)
        compile(tree, '<diagnostic>', 'exec')
    except (SyntaxError, TypeError, ValueError) as error:
        return dict(status='failed', category='program_error', error_type=type(error).__name__,
            reason=str(error), geometry_verdict='not_established', tool_executed=False, new_evidence=False)
    imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split('.')[0])
    missing = sorted(imports - set(sys.stdlib_module_names) - set(IMPORTS))
    if missing:
        return dict(status='failed', category='program_error', error_type='ModuleNotFoundError',
            reason='Not mounted in the numeric sandbox: ' + ', '.join(missing), available_imports=list(IMPORTS),
            next_action='Use the available numeric libraries; fix code, not the mesh. No execution or geometry attempt was consumed.',
            geometry_verdict='not_established', tool_executed=False, new_evidence=False)
    return None


def summary(value, pointer=''):
    if isinstance(value, dict):
        if len(value) > 48:
            critical = {key: summary(child, pointer + '/' + key) for key, child in value.items()
                if key in ('reason', 'failure', 'error', 'warnings', 'status', 'checks', 'measurements')}
            return dict(critical, detail_pointer=pointer, count=len(value), keys=list(value)[:24],
                retained_in='work/diagnosis.json', omitted_from_context_only=True)
        return {key: summary(child, pointer + '/' + key.replace('~', '~0').replace('/', '~1'))
            for key, child in value.items()}
    if isinstance(value, list) and len(value) > 24:
        return dict(detail_pointer=pointer, count=len(value), preview=[summary(child, pointer + '/' + str(index))
            for index, child in enumerate(value[:3])],
            retained_in='work/diagnosis.json', omitted_from_context_only=True)
    if isinstance(value, list):
        return [summary(child, pointer + '/' + str(index)) for index, child in enumerate(value)]
    if isinstance(value, str) and len(value) > 2000:
        return dict(detail_pointer=pointer, characters=len(value), preview=value[:600],
            retained_in='work/diagnosis.json', omitted_from_context_only=True)
    return value


def collect(root, work):
    source = Path(work) / 'diagnosis.json'
    if source.is_symlink() or not source.is_file() or source.stat().st_size > MAX_BYTES:
        raise ValueError('Diagnosis must be regular JSON of at most 4 MiB; save bulky arrays as separate artifacts')
    value = json.loads(source.read_text(), parse_constant=lambda token: invalid_number(token))
    if not isinstance(value, dict):
        raise ValueError('Diagnosis must be an object, not a status claim')
    result = value
    if len(json.dumps(value, ensure_ascii=False).encode()) > MAX_INLINE:
        result = summary(value)
        for key in ('media', 'images'):
            if key in value:
                result[key] = value[key]
        for key, child in list(result.items()):
            if key not in ('media', 'images') and len(json.dumps(child, ensure_ascii=False).encode()) > 5000:
                result[key] = dict(detail_pointer='/' + key.replace('~', '~0').replace('/', '~1'),
                    retained_in='work/diagnosis.json', count=len(value[key]) if isinstance(value[key], (list, dict)) else None,
                    omitted_from_context_only=True)
        result['_diagnostic_detail'] = dict(path='work/diagnosis.json', sha256=digest(source),
            bytes=source.stat().st_size, summary_only=True, instruction='read_diagnostic with pointer/offset/limit reads exact retained data')
    save(Path(root) / 'diagnosis.json', result)
    return result


def invalid_number(token):
    raise ValueError('Non-finite diagnostic value: ' + token)


def read_detail(backend, role, identity, pointer, offset=0, limit=24):
    record, directory, hashes = backend.diagnostic_trial(role, identity)
    source = directory / 'work/diagnosis.json' if directory else None
    if not source or not source.is_file() or hashes.get('work/diagnosis.json') != digest(source):
        raise ValueError('Diagnostic details missing or changed; do not substitute another run')
    value = read(source)
    if pointer and not pointer.startswith('/'):
        raise ValueError('Use an exact JSON pointer beginning with /, or empty for root')
    try:
        for part in pointer.split('/')[1:] if pointer else []:
            part = part.replace('~1', '/').replace('~0', '~')
            value = value[int(part)] if isinstance(value, list) else value[part]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError('Unknown diagnostic detail pointer: ' + pointer) from error
    total = len(value) if isinstance(value, (list, dict, str)) else None
    if isinstance(value, (list, str)):
        value = value[offset:offset + limit]
    elif isinstance(value, dict):
        value = dict(list(value.items())[offset:offset + limit])
    content = ([summary(child, pointer + '/' + str(index)) for index, child in enumerate(value, start=offset)]
        if isinstance(value, list) else summary(value, pointer))
    return dict(id=identity, pointer=pointer, offset=offset, total=total, content=content,
        sha256=digest(source), new_evidence=False, new_information=False, geometry_acceptance=False,
        next_offset=offset + limit if total is not None and offset + limit < total else None)


def account(state, result, before_count, previous_pending):
    pending = state.data.get('pending') or {}
    if pending.get('kind') == 'diagnostic_progress_review' and previous_pending is None:
        state.data['pending'] = None
    fresh = (result.get('status') == 'completed' and result.get('new_evidence') is True
        and not result.get('cached') and not result.get('dependency_reuse_of'))
    state.data['diagnostics_since_review'] = before_count + int(fresh)
    if state.data['diagnostics_since_review'] >= 8 and not state.data.get('pending'):
        state.data['pending'] = dict(kind='diagnostic_progress_review', source_role=result['owner'],
            from_stage=state.next_stage(), reason='Eight new measurements: coordinate a concrete candidate or discriminating question. '
                'This is a soft checkpoint; there is no fixed diagnostic execution cap.')
        state.data['diagnostics_since_review'] = 0
    if result.get('status') == 'failed':
        result['execution_classification'] = dict(category='program_error', geometry_verdict='not_established',
            next_action='Inspect actual failure findings; repair the diagnostic locally without regenerating geometry.')
    state.commit()
