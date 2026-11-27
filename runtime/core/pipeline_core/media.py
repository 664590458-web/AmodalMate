import diagnostic_delivery_v1 as delivery
import evidence_delivery_repair_v1 as image_policy
from workflow_evidence_v1 import resolve_image


def collect(state, role):
    from full_current_context_v1 import ACTIVE
    if role not in ('mm', 'trellis', 'assembly', 'global'):
        return ([], dict(status='not_authorized', delivered=[], errors=[]))
    allowed_b = role in ('assembly', 'global') and image_policy.b_available(state, 'assembly')
    from .evidence_handoff import image_selection_state
    explicit = image_policy.explicit_references(image_selection_state(state))
    rows = list(reversed(state.data.get('diagnostics', [])))
    rows.sort(key=lambda row: row['id'] not in explicit)
    (images, errors, deferred, seen, eligible) = ([], [], [], set(), set())
    for diagnostic in rows:
        owner = diagnostic.get('owner')
        partner = image_policy.trusted_partner(state, diagnostic) if diagnostic.get('B_available') and allowed_b else False
        if diagnostic.get('status') != 'completed' or (diagnostic.get('scope') != state.scope() and (not partner)) or (diagnostic.get('B_available') and (not allowed_b)) or (diagnostic.get('dependency_basis', {}).get('kind') == 'trusted_B_local_inspection' and (not partner)):
            continue
        if not (owner == role or (role == 'global' and (owner == 'assembly' and allowed_b or (owner in ('mm', 'trellis') and diagnostic['id'] in explicit)))):
            continue
        eligible.add(diagnostic['id'])
        findings = diagnostic.get('findings', {})
        declared = [name for key in ('media', 'images') if isinstance(findings.get(key), list) for name in findings[key] if isinstance(name, str)]
        for name in dict.fromkeys(declared):
            if len(images) >= image_policy.MAX_IMAGES and (not ACTIVE.get()):
                deferred.append(dict(diagnostic=diagnostic['id'], name=image_policy.Path(name).name, reason='image_envelope_limit'))
                continue
            try:
                path = resolve_image(state, diagnostic, name)
            except (OSError, ValueError, image_policy.Image.DecompressionBombError) as error:
                errors.append(dict(diagnostic=diagnostic['id'], name=image_policy.Path(name).name, reason=str(error)[:160]))
                continue
            if path not in seen:
                images.append(dict(id=diagnostic['id'], path=path))
                seen.add(path)
    delivered = [dict(diagnostic=row['id'], name=row['path'].name) for row in images]
    delivered_ids = {row['id'] for row in images}
    return (images, dict(status=('delivered_with_errors' if errors else 'delivered') if images else 'delivery_failed' if errors else 'no_current_authorized_images', delivered=delivered, errors=errors, deferred=deferred, requested_current_missing=sorted((explicit & eligible) - delivered_ids), scope='current authorized diagnostics and hash-bound immutable B inspections', new_experiment_progress=False))


def append_images(messages, state, role):
    (images, receipt) = collect(state, role)
    content = messages[1]['content']
    existing = {row.get('image_url') for row in content if row.get('type') == 'input_image' and isinstance(row.get('image_url'), str)}
    for row in images:
        message = delivery.image_message(row['path'])
        if message.get('image_url') in existing:
            continue
        content.append(dict(type='input_text', text='Verified diagnostic image ' + row['id'] + '/' + row['path'].name + '; actual attached pixels, not independent acceptance and not new experiment progress.'))
        content.append(message)
        existing.add(message.get('image_url'))
    content.append(dict(type='input_text', text=delivery.json.dumps(dict(diagnostic_media_delivery=receipt), ensure_ascii=False)))
    return messages
