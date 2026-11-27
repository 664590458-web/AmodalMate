from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
from pathlib import Path

from common import digest, object_hash


MODE = 'full_current_v1'
ACTIVE = ContextVar('full_current_context_v1', default=False)
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_IMAGES = 64
INSTRUCTIONS = '''Full current effective context; aggressive context compaction is disabled.
The inherited system policies and current structured contracts below are delivered in full. Current workflow
overrides, advertised tool schemas, current frozen budgets and explicit current evidence bindings take precedence
over superseded historical descriptions. In particular: use structured tool arguments, continuous single-case
scheduling, current soft diagnostic coordination, the current GPU solid executor, and numerical geometry consistency.
Do not revive legacy hard diagnostic windows, old A-only candidate gates or exact floating-point coordinate identity.
Current code, validation requirements, approval scope, numeric receipts and errors are inline, not context_detail
or $snapshot_ref substitutes. Older referenced evidence is explicitly historical; it does not become current or
accepted by inclusion. Completeness never expands role permissions, B/GT access, geometry acceptance or budgets.
An absent or stale binding is an actionable blocker, not permission to guess. Oversized or unverifiable current
context must stop explicitly, never silently truncate, summarize away failures or drop policies to fit.'''


class ContextIntegrityError(ValueError):
    pass


def enabled(state):
    return state.spec.get('workflow_convergence_v1', {}).get('context_mode') == MODE


@contextmanager
def scope(state):
    token = ACTIVE.set(enabled(state))
    try:
        yield
    finally:
        ACTIVE.reset(token)


def full_diagnostic(state, diagnostic):
    result = copy.deepcopy(diagnostic)
    directory = state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox'
    code_hash = diagnostic.get('artifact_files', {}).get('program.py')
    if code_hash:
        program = directory / 'program.py'
        if (not program.is_file() or program.is_symlink() or not program.resolve().is_relative_to(directory.resolve())
                or program.stat().st_size > 1024 * 1024 or digest(program) != code_hash):
            raise ContextIntegrityError('Current diagnostic program is missing or changed: ' + diagnostic['id'])
        result['program'] = program.read_text()
    detail = result.get('findings', {}).get('_diagnostic_detail')
    if not detail:
        return result
    source = directory / 'work/diagnosis.json'
    if (detail.get('path') != 'work/diagnosis.json' or not source.is_file()
            or not source.resolve().is_relative_to(directory.resolve())
            or any(path.is_symlink() for path in (source, *source.parents) if path.is_relative_to(state.directory))
            or source.stat().st_size > 4 * 1024 * 1024
            or digest(source) != detail.get('sha256')
            or diagnostic.get('artifact_files', {}).get('work/diagnosis.json') != detail.get('sha256')):
        raise ContextIntegrityError('Full current diagnostic is missing or changed: ' + diagnostic['id'])
    result['findings'] = json.loads(source.read_text())
    result['full_detail_provenance'] = dict(path=str(source), sha256=detail['sha256'], summary_used=False)
    return result


def enrich(messages, state, role):
    if not enabled(state):
        return messages
    from diagnostic_delivery_v1 import explicit_references, references
    from interface_access import b_available
    import collaboration
    delivered = copy.deepcopy(messages)
    body = json.loads(delivered[1]['content'][0]['text'])
    allowed_b = role in ('assembly', 'global') and b_available(state, 'assembly')
    referenced = explicit_references(state) | references(body.get('current_attempt'))
    forwarded = set(state.data.get('forwarded_evidence', {}).get(role, []))
    referenced |= forwarded
    regions = []
    if allowed_b or role == 'global' and (state.data.get('pending') or {}).get('kind') == 'region':
        current_basis = collaboration.basis(state)
        repair = state.latest('repair') or {}
        requested_region = (state.data.get('pending') or {}).get('region_id')
        for region in state.data.get('regions', []):
            matches = region.get('repair_plan', {}).get('basis') == current_basis
            if matches or region['region_id'] in (repair.get('region_id'), requested_region):
                row = copy.deepcopy(region)
                row['current_binding'] = matches
                regions.append(row)
                referenced |= references(region)
        body['regions'] = regions
        if body.get('region_proposal'):
            body['region_proposal'] = next((row for row in regions if row['region_id'] == requested_region), body['region_proposal'])
        body['current_versions'] = [copy.deepcopy(row) for row in state.data.get('versions', []) if row.get('basis') == current_basis]
        body['current_downstream_feedback'] = [copy.deepcopy(row) for row in state.data.get('downstream_feedback', []) if row.get('basis') == current_basis]
    selected = []
    for diagnostic in state.data.get('diagnostics', []):
        identity = diagnostic['id']
        same_scope = diagnostic.get('scope') == state.scope()
        owner = diagnostic.get('owner')
        permitted = owner == role or identity in forwarded or (role == 'global' and
            (owner == 'assembly' and allowed_b or owner in ('mm', 'trellis') and identity in referenced))
        if (not permitted or diagnostic.get('B_available') and not allowed_b
                or not (same_scope or identity in referenced)):
            continue
        row = full_diagnostic(state, diagnostic)
        row['current_scope'] = same_scope
        row['historical_reference_only'] = not same_scope
        selected.append(row)
    body['diagnostics'] = selected
    if role in ('mm', 'trellis') or allowed_b:
        body['recent_role_transactions'] = [copy.deepcopy(row) for row in state.data.get('transactions', [])
            if row.get('role') == role and row.get('status') == 'completed'][-4:]
    body['current_context_delivery'] = dict(mode=MODE, list_truncation=False,
        code_pointer_substitution=False, reference_encoding=False, current_diagnostic_count=len(selected),
        history_policy='Existing recent role history plus all currently bound plans and explicitly referenced evidence; not all archived runs')
    delivered[1]['content'][0]['text'] = json.dumps(body, ensure_ascii=False, allow_nan=False)
    return delivered


def check_envelope(messages):
    text_bytes = 0
    images = 0
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            text_bytes += len(content.encode())
        elif isinstance(content, list):
            for item in content:
                if item.get('type') in ('input_text', 'text'):
                    text_bytes += len(item.get('text', '').encode())
                elif item.get('type') == 'input_image':
                    images += 1
    if text_bytes > MAX_TEXT_BYTES or images > MAX_IMAGES:
        raise ContextIntegrityError('Full current context exceeds the explicit delivery envelope '
            f'({text_bytes} text bytes, {images} images); no content was truncated or sent')
    return dict(mode=MODE, text_bytes=text_bytes, images=images,
        payload_hash=object_hash(messages), silently_omitted=False)
