import copy
import json
from pathlib import Path

from . import diagnostic_delivery as delivery
from .storage import digest, object_hash


POLICY = 'diagnostic_handoff_delivery_v1'
INTERNAL = {'diagnostics_seen', 'review_history'}
EXACT = ('exact_diagnostic_page', 'exact_diagnostic_read', 'exact_context_page', 'exact_context_read')
PREARTIFACT_COORDINATION = frozenset(('escalation', 'diagnostic_progress_review', 'no_progress',
    'repeated_action', 'region'))
INSTRUCTIONS = '''Diagnostic handoff delivery: diagnostics_seen is an internal review checkpoint, NOT proof
that an agent read each record and NOT a request to inline its contents. Current handoff findings, actual
review/plan references and unresolved applicable defects are delivered directly. Other authorized diagnoses
are historical indexes with exact read_diagnostic access, not absent measurements or passes. Source owner
and receiving role differ: forwarded evidence remains owned by its producer. Read-only access never grants
execution/reuse authority or B/GT access. Handoff findings are recorded specialist evidence, not independent
acceptance. An issue_report may precede the reported stage output; its source_basis binds this run's
inputs, current retained upstream artifacts and diagnostic sources, never an invented stage output.
Issue reports do not accept geometry or authorize a repair. Missing or stale handoff evidence is a
technical delivery fault, not a geometric defect.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise delivery.DeliveryError('Diagnostic handoff delivery requires its exact frozen binding')
    from . import diagnostic_evidence_delivery
    if not diagnostic_evidence_delivery.enabled(state):
        raise delivery.DeliveryError('Diagnostic handoff requires explicitly bound evidence delivery v2')
    if state.spec.get('workflow_convergence_v1', {}).get('context_mode') != 'full_current_v1':
        raise delivery.DeliveryError('Diagnostic handoff requires the explicit full_current_v1 context selection')
    return True


def refs(value):
    if isinstance(value, str):
        return {value} if value.startswith('diagnostic_') and value[11:].isdigit() else set()
    if isinstance(value, dict):
        return set().union(*(refs(child) for key, child in value.items()
            if key not in INTERNAL and key not in ('history', 'histories', 'transactions', 'events', 'program', 'code')))
    if isinstance(value, list):
        return set().union(*(refs(child) for child in value))
    return set()


def strip_internal(value):
    if isinstance(value, dict):
        if any(value.get(key) for key in EXACT):
            return copy.deepcopy(value)
        return {key: copy.deepcopy(child) if key in ('methods', 'method_safety_notices', 'program', 'code')
            else strip_internal(child) for key, child in value.items() if key not in INTERNAL}
    if isinstance(value, list):
        return [strip_internal(child) for child in value]
    return copy.deepcopy(value)


def handoffs(state):
    return state.data.get('workflow', {}).get(POLICY, {}).get('handoffs', {})


def active_ids(state, role):
    result = refs(state.data.get('pending')) | refs(state.data.get('consultation'))
    result |= refs(state.data.get('forwarded_evidence', {}).get(role, []))
    result |= refs(state.data.get('workflow', {}).get(POLICY, {}).get('unhanded', {}).get(role, []))
    pending = state.data.get('pending') or {}
    stage = pending.get('stage') or pending.get('from_stage') or state.next_stage()
    attempt = state.latest(stage) if stage else None
    if attempt:
        result |= refs(attempt.get('plan'))
        if pending.get('kind') == 'handoff' and pending.get('attempt') == attempt['id']:
            result |= refs(attempt.get('geometry_review'))
            review = attempt.get('review') or {}
            result |= refs({key: review.get(key) for key in ('review_evidence_ids', 'solid_audit')})
    card = state.data.get('task_cards', {})
    if isinstance(card, dict):
        result |= refs(card.get('current', card.get(role)))
    elif card:
        from task_card import snapshot
        visible_card = snapshot(state, role)
        for key in ('confirmed', 'uncertain', 'obstacle', 'next_step'):
            values = visible_card.get(key)
            for entry in values if isinstance(values, list) else [values]:
                if isinstance(entry, dict) and entry.get('current'):
                    result |= refs(entry)
    for store in state.data.get('workflow', {}).values():
        if isinstance(store, dict) and store.get('active_issue'):
            for issue in store.get('issues', []):
                if issue.get('id') == store['active_issue'] and issue.get('status') == 'open' and issue.get('assessments'):
                    result |= refs(issue['assessments'][-1])
        if isinstance(store, dict) and isinstance(store.get('defects'), dict):
            for defect in store['defects'].values():
                if not defect.get('closed_at'):
                    result |= refs(defect.get('definition'))
    for grant in handoffs(state).values():
        if grant['recipient'] == role and current_handoff(state, grant):
            result.update(grant['diagnostic_ids'])
    return result


def issue_basis(state):
    inputs = delivery.regular(state.directory, 'inputs.json')
    current = {}
    for stage, identity in state.data.get('current', {}).items():
        attempt = state.latest(stage) if identity else None
        if identity and (not attempt or attempt['id'] != identity
                or attempt.get('status') in ('reserved', 'running', 'invalidated')
                or not attempt.get('artifact_hash')):
            raise delivery.DeliveryError('Issue report has an unavailable current source: ' + stage)
        if attempt and object_hash(attempt.get('files', {})) != attempt['artifact_hash']:
            raise delivery.DeliveryError('Issue report source manifest changed: ' + stage)
        current[stage] = None if not attempt else {key: attempt.get(key) for key in ('id', 'status', 'artifact_hash')}
    return dict(version='issue_report_sources_v1', run=str(Path(state.directory).resolve()),
        inputs_sha256=digest(inputs), scope=state.scope(), current=current)


def current_grant(state, grant):
    if grant.get('grant_kind') == 'issue_report':
        return grant.get('source_basis') == issue_basis(state)
    attempt = next((row for row in state.data.get('attempts', []) if row['id'] == grant['attempt']), None)
    return bool(attempt and attempt.get('artifact_hash') == grant['artifact_hash']
        and state.data.get('current', {}).get(grant['stage']) == attempt['id'])


def current_handoff(state, grant):
    if (state.data.get('pending') or {}).get('diagnostic_handoff_hash') != object_hash(grant):
        return False
    valid = current_grant(state, grant)
    if not valid and grant.get('grant_kind') == 'issue_report':
        raise delivery.DeliveryError('Current issue report source binding changed')
    return valid


def image_selection_state(state):
    if not enabled(state):
        return state
    pending = state.data.get('pending') or {}
    grant = next((row for row in handoffs(state).values() if current_handoff(state, row)), None)
    if not grant:
        return state
    view = copy.copy(state)
    view.data = dict(state.data, pending={key: value for key, value in pending.items()
        if key not in ('diagnostic_ids', 'diagnostic_handoff_hash')})
    if grant.get('previous_pending_diagnostic_ids') is not None:
        view.data['pending']['diagnostic_ids'] = grant['previous_pending_diagnostic_ids']
    return view


def authorized(state, role, record):
    if not enabled(state) or role not in ('mm', 'trellis', 'assembly', 'global'):
        return False
    from interface_access import b_available
    if record.get('B_available') and (role not in ('assembly', 'global') or not b_available(state, 'assembly')):
        return False
    if record.get('owner') == role:
        return True
    identity = record['id']
    if identity in state.data.get('forwarded_evidence', {}).get(role, []):
        return True
    for grant in handoffs(state).values():
        if grant['recipient'] != role or identity not in grant['diagnostic_ids']:
            continue
        valid = current_grant(state, grant)
        if not valid and grant.get('grant_kind') == 'issue_report':
            current_handoff(state, grant)
            continue
        if valid:
            expected = grant['sources'][identity]
            if expected != source_identity(record):
                raise delivery.DeliveryError('Handoff source version changed: ' + identity)
            return True
    if role == 'global':
        pending = state.data.get('pending') or {}
        stage = pending.get('stage') or pending.get('from_stage') or state.next_stage()
        attempt = state.latest(stage) if stage else None
        old_permission = refs(attempt) | refs(pending) | refs(state.data.get('consultation'))
        return record.get('owner') in ('mm', 'trellis', 'assembly') and identity in old_permission
    return False


def source_identity(record):
    result = dict(owner=record['owner'], scope=record.get('scope'), geometry_basis=record.get('geometry_basis'),
        result_hash=record.get('result_hash'), files=copy.deepcopy(record.get('artifact_files', {})))
    if delivery.trusted_builtin(record):
        result['trusted_source'] = copy.deepcopy({key: record[key] for key in ('root', 'dependency_basis',
            'assembly_bundle_basis', 'dependency_artifacts', 'assembly_bundle_artifacts') if key in record})
    return result


def trial(backend, role, identity):
    record = next((row for row in backend.state.data.get('diagnostics', []) if row['id'] == identity), None)
    if not enabled(backend.state):
        return backend.diagnostic_trial(role, identity)
    recipient = role
    if record and record.get('owner') != role:
        if not authorized(backend.state, role, record):
            raise PermissionError('Read only specifically authorized diagnostic handoff evidence')
        recipient = record['owner']
    try:
        return backend.diagnostic_trial(recipient, identity)
    except PermissionError:
        raise
    except (ValueError, OSError) as error:
        raise delivery.DeliveryError('Diagnostic evidence unavailable or changed: ' + identity) from error


def read_metadata(state, role, record, metadata):
    if not enabled(state):
        return metadata
    if not authorized(state, role, record):
        raise PermissionError('No diagnostic read authorization for receiving role')
    return dict(metadata, receiver=role, read_only=True, allowed_content=['findings', 'program'],
        artifact_version=source_identity(record), delivery_policy=binding())


def publish(state, owner, identities):
    if not enabled(state) or owner == 'global' or not identities:
        return
    pending = state.data.get('pending')
    if not pending:
        return
    stage = pending.get('stage', pending.get('from_stage')) or state.next_stage()
    attempt = state.latest(stage)
    source = dict(stage=stage, attempt=attempt['id'] if attempt else None,
        artifact_hash=attempt.get('artifact_hash') if attempt else None)
    if not attempt or not attempt.get('artifact_hash'):
        if pending.get('kind') not in PREARTIFACT_COORDINATION:
            raise delivery.DeliveryError('Diagnostic handoff requires a retained source artifact')
        if pending.get('source_role', owner) != owner:
            raise delivery.DeliveryError('Issue report producer does not match its pending source role')
        source.update(grant_kind='issue_report', source_basis=issue_basis(state))
    records = {row['id']: row for row in state.data.get('diagnostics', [])}
    previous = next((row for row in handoffs(state).values() if current_handoff(state, row)), None)
    identities = set(identities)
    if stage == 'cleanup' and attempt and attempt.get('cleanup_review', {}).get('verdict') == 'rejected':
        from .cleanup_visual import verify_comparison
        comparison, _, _ = verify_comparison(state, attempt)
        identities.add(comparison['diagnostic'])
    if previous and previous['producer'] == owner and all(previous.get(key) == value for key, value in source.items()):
        for identity in previous['diagnostic_ids']:
            if identity not in records or source_identity(records[identity]) != previous['sources'][identity]:
                raise delivery.DeliveryError('Current handoff evidence changed: ' + identity)
        identities.update(previous['diagnostic_ids'])
    selected = []
    sources = {}
    for identity in sorted(set(identities)):
        record = records.get(identity)
        if not record or not authorized(state, owner, record):
            raise delivery.DeliveryError('Unauthorized diagnostic handoff: ' + identity)
        if source.get('grant_kind') == 'issue_report':
            if record.get('status') not in ('completed', 'failed'):
                raise delivery.DeliveryError('Issue report requires committed diagnostic evidence: ' + identity)
            if record.get('status') == 'failed' and (not record.get('findings')
                    or record.get('result_hash') != object_hash(record['findings'])):
                raise delivery.DeliveryError('Failed diagnostic findings changed: ' + identity)
            if record.get('status') == 'completed' and not delivery.trusted_builtin(record):
                program = delivery.regular(state.directory, 'diagnostics/' + identity + '/sandbox/program.py')
                if digest(program) != record.get('artifact_files', {}).get('program.py'):
                    raise delivery.DeliveryError('Diagnostic program source changed: ' + identity)
        if record.get('status') == 'completed':
            delivery.source(state, record)
        sources[identity] = source_identity(record)
        selected.append(identity)
    original_ids = previous.get('previous_pending_diagnostic_ids') if previous else pending.get('diagnostic_ids')
    grant = dict(recipient='global', producer=owner, **source, diagnostic_ids=selected, sources=sources,
        specialist_measurements_not_acceptance=True, previous_pending_diagnostic_ids=original_ids)
    store = state.data.setdefault('workflow', {}).setdefault(POLICY, {})
    store.setdefault('handoffs', {})[owner] = grant
    pending['diagnostic_ids'] = selected
    pending['diagnostic_handoff_hash'] = object_hash(grant)


def after_action(state, role, action, arguments, result):
    if not enabled(state) or role == 'global':
        return
    store = state.data.setdefault('workflow', {}).setdefault(POLICY, {})
    produced = store.setdefault('unhanded', {}).setdefault(role, [])
    identity = result.get('id')
    if action in ('diagnose', 'render_views') and isinstance(identity, str) and identity.startswith('diagnostic_'):
        if identity not in produced:
            produced.append(identity)
    nested = result.get('post_edit_diagnosis', {})
    if nested.get('id') and nested['id'] not in produced:
        produced.append(nested['id'])
    if state.data.get('pending') and (action in ('review_stage', 'escalate', 'pause_task', 'return_advice')
            or result.get('read_only_group_complete')
            or (state.data['pending'].get('kind') == 'diagnostic_progress_review'
                and action in ('diagnose', 'render_views'))):
        identities = set(produced) | refs(arguments)
        publish(state, role, identities)
        produced.clear()


def index(state, role, record):
    if delivery.trusted_builtin(record):
        delivery.source(state, record)
        return dict(copy.deepcopy(record), delivery_fallback_reason='Verified built-in diagnostic retained in full; no agent program')
    files = record.get('artifact_files', {})
    metadata = dict(id=record['id'], owner=record['owner'], status=record['status'],
        scope=record.get('scope'), geometry_basis=record.get('geometry_basis'),
        current_scope=record.get('scope') == state.scope(), historical_reference_only=True,
        source_sha256=files.get('work/diagnosis.json'), program_sha256=files.get('program.py'),
        unexpanded=True, not_an_acceptance_verdict=True)
    if record.get('status') == 'completed' and files.get('work/diagnosis.json') and files.get('program.py'):
        from .diagnostic_evidence_delivery import metadata as make_metadata, read_reference
        bound = read_metadata(state, role, record, make_metadata(state, record,
            files['work/diagnosis.json'], files['program.py']))
        metadata['read'] = dict(action='read_diagnostic', arguments=dict(identity=record['id'],
            pointer='', offset=0, limit=24, include_code=False, source_sha256=bound['source_sha256'],
            program_sha256=bound['program_sha256'], evidence_ref=read_reference(bound)))
    else:
        metadata['unavailable_detail_reason'] = record.get('reason', 'No verified completed diagnostic file')
        for key in ('error', 'error_type', 'reason', 'classification'):
            if key in record:
                metadata[key] = copy.deepcopy(record[key])
    return metadata


def enrich(messages, state, role, legacy):
    if not enabled(state):
        return legacy.enrich(messages, state, role)
    chosen = active_ids(state, role)
    permitted = [row for row in state.data.get('diagnostics', []) if authorized(state, role, row)]
    for record in permitted:
        if record['id'] in chosen and record.get('status') == 'completed':
            delivery.source(state, record)
            if delivery.trusted_builtin(record):
                continue
            path = delivery.regular(state.directory, 'diagnostics/' + record['id'] + '/sandbox/program.py')
            if digest(path) != record.get('artifact_files', {}).get('program.py'):
                raise delivery.DeliveryError('Diagnostic program source changed: ' + record['id'])
    view = copy.copy(state)
    view.data = strip_internal(state.data)
    view.data['diagnostics'] = [copy.deepcopy(row) for row in permitted if row['id'] in chosen]
    view.data.setdefault('forwarded_evidence', {})[role] = sorted(chosen)
    output = copy.deepcopy(messages)
    body = json.loads(output[1]['content'][0]['text'])
    body = strip_internal(body)
    output[1]['content'][0]['text'] = json.dumps(body, ensure_ascii=False)
    output = legacy.enrich(output, view, role)
    body = json.loads(output[1]['content'][0]['text'])
    body['diagnostic_history_index'] = [index(state, role, row) for row in permitted if row['id'] not in chosen]
    body['diagnostic_read_access'] = [dict(identity=row['id'], read=index(state, role, row)['read'])
        for row in permitted if row['id'] in chosen and row.get('status') == 'completed'
        and not delivery.trusted_builtin(row) and row.get('artifact_files', {}).get('work/diagnosis.json')
        and row.get('artifact_files', {}).get('program.py')]
    body.setdefault('current_context_delivery', {}).update(diagnostic_policy=POLICY,
        history_policy='Internal review checkpoints do not select diagnostic bodies', code_pointer_substitution=True)
    grants = [grant for grant in handoffs(state).values() if grant['recipient'] == role and current_handoff(state, grant)]
    if grants:
        from .actions import available
        legal = available(state, role) if hasattr(state, 'role') else []
        body['current_diagnostic_handoffs'] = [dict(producer=grant['producer'], stage=grant['stage'],
            attempt=grant['attempt'], artifact_hash=grant['artifact_hash'], diagnostic_ids=grant['diagnostic_ids'],
            findings_in='diagnostics', declared_outcomes=declared_outcomes(state, grant), legal_next_actions=legal,
            missing_outcome_fields_mean='not_declared_not_resolved; inspect actual results, no inferred geometric conclusion')
            for grant in grants]
    output[1]['content'][0]['text'] = json.dumps(body, ensure_ascii=False)
    output[0]['content'] += '\n' + INSTRUCTIONS
    if 'rule_delivery_v1' not in state.spec:
        output[0]['content'] = rewrite_rules(output[0]['content'], state)
    append_images(output, state, role, grants)
    return output


def rewrite_rules(text, state):
    if not enabled(state):
        return text
    return text.replace(
        'Current code, validation requirements, approval scope, numeric receipts and errors are inline, not context_detail\nor $snapshot_ref substitutes.',
        'Current approval scope, requirements, decision evidence and errors remain direct. Verified diagnostic arrays and\nprograms use hash-bound exact reading; historical diagnoses are indexed unless currently referenced.')


def declared_outcomes(state, grant):
    records = {row['id']: row for row in state.data['diagnostics']}
    result = []
    for identity in grant['diagnostic_ids']:
        record = records[identity]
        value = delivery.source(state, record)[0] if record['status'] == 'completed' else record.get('findings', {})
        result.append(dict(id=identity, execution_status=record['status'], declared={key: copy.deepcopy(value[key])
            for key in ('classification', 'conclusion', 'resolved', 'unresolved', 'remaining_issues',
                'material_observations', 'errors', 'warnings', 'limitations') if key in value}))
    return result


def append_images(messages, state, role, grants):
    from PIL import Image
    from body_partner_evidence_v1 import image_message
    content = messages[1]['content']
    existing = {item.get('image_url') for item in content if item.get('type') == 'input_image'}
    records = {row['id']: row for row in state.data.get('diagnostics', [])}
    for identity in dict.fromkeys(identity for grant in grants for identity in grant['diagnostic_ids']):
        record = records[identity]
        if record.get('status') != 'completed':
            continue
        findings, _ = delivery.source(state, record)
        media = [name for key in ('media', 'images')
            for name in (findings.get(key) if isinstance(findings.get(key), list) else []) if isinstance(name, str)]
        for name in dict.fromkeys(media):
            relative = Path(name)
            if relative.is_absolute() and relative.is_relative_to('/work'):
                relative = Path('work') / relative.relative_to('/work')
            if relative.parts[:1] != ('work',) or relative.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                raise delivery.DeliveryError('Unsupported handoff image path')
            root = Path(state.directory) / 'diagnostics' / identity / 'sandbox'
            path = delivery.regular(root, relative)
            if path.stat().st_size > 16 * 1024**2 or digest(path) != record.get('artifact_files', {}).get(relative.as_posix()):
                raise delivery.DeliveryError('Handoff image source changed')
            with Image.open(path) as image:
                image.verify()
            message = image_message(path)
            if message['image_url'] not in existing:
                content.append(dict(type='input_text', text='Authorized diagnostic handoff image ' + identity + '/' + relative.name
                    + '; source scope=' + str(record.get('scope')) + '; not independent acceptance.'))
                content.append(message)
                existing.add(message['image_url'])


def finalize(messages, state, role):
    if not enabled(state):
        return messages
    from .interface_delivery import slots, put
    records = {row['id']: row for row in state.data.get('diagnostics', [])}
    chosen = active_ids(state, role)

    def visit(value):
        if isinstance(value, dict):
            if any(value.get(key) for key in EXACT):
                return copy.deepcopy(value)
            record = records.get(value.get('id')) if isinstance(value.get('id'), str) else None
            if record and ('findings' in value or 'program' in value):
                if not authorized(state, role, record):
                    raise delivery.DeliveryError('Unauthorized diagnostic entered final request')
                if record['id'] not in chosen:
                    return index(state, role, record)
            return {key: copy.deepcopy(child) if key in ('methods', 'method_safety_notices', 'program', 'code')
                else visit(child) for key, child in value.items() if key not in INTERNAL}
        if isinstance(value, list):
            return [visit(child) for child in value]
        return copy.deepcopy(value)

    output = copy.deepcopy(messages)
    for position in slots(messages):
        value = visit(position[3])
        if value != position[3]:
            put(output, position, value)
    return output
