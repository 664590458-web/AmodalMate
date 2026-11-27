import json
from pathlib import Path

from PIL import Image
from common import digest
from interface_access import b_available
from body_partner_evidence_v1 import image_message


def references(value):
    if isinstance(value, str):
        return {value} if value.startswith('diagnostic_') and value[11:].isdigit() else set()
    if isinstance(value, list):
        return set().union(*(references(item) for item in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(references(item) for item in value.values())) if value else set()
    return set()


def explicit_references(state):
    pending = state.data.get('pending') or {}
    consultation = state.data.get('consultation') or {}
    return references(pending) | references(consultation)


def collect(state, role):
    if role not in ('mm', 'trellis', 'assembly', 'global'):
        return [], dict(status='not_authorized', delivered=[], errors=[])
    allowed_b = role in ('assembly', 'global') and b_available(state, 'assembly')
    explicit = explicit_references(state)
    errors = []
    for diagnostic in reversed(state.data.get('diagnostics', [])):
        owner = diagnostic.get('owner')
        if (diagnostic.get('status') != 'completed' or diagnostic.get('scope') != state.scope()
                or (diagnostic.get('B_available') and not allowed_b)):
            continue
        if not (owner == role or role == 'global' and
                (owner == 'assembly' and allowed_b or owner in ('mm', 'trellis') and diagnostic['id'] in explicit)):
            continue
        findings = diagnostic.get('findings', {})
        declared = []
        for key in ('media', 'images'):
            value = findings.get(key, [])
            if isinstance(value, list):
                declared += [name for name in value if isinstance(name, str)]
        if not declared:
            continue
        root = state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox'
        images = []
        for name in dict.fromkeys(declared):
            relative = Path(name)
            if relative.is_absolute() and relative.is_relative_to('/work'):
                relative = Path('work') / relative.relative_to('/work')
            path = root / relative
            reason = None
            if (relative.is_absolute() or relative.parts[:1] != ('work',) or '..' in relative.parts
                    or relative.suffix.lower() not in ('.png', '.jpg', '.jpeg')
                    or not path.resolve().is_relative_to(root.resolve())
                    or any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(state.directory))):
                reason = 'unauthorized_path'
            elif not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
                reason = 'missing_or_oversized'
            elif diagnostic.get('artifact_files', {}).get(relative.as_posix()) != digest(path):
                reason = 'artifact_hash_mismatch'
            else:
                try:
                    with Image.open(path) as image:
                        image.verify()
                except (OSError, ValueError, Image.DecompressionBombError):
                    reason = 'invalid_image'
            if reason:
                errors.append(dict(diagnostic=diagnostic['id'], name=relative.name, reason=reason))
                continue
            images.append(dict(id=diagnostic['id'], path=path))
            if len(images) == 4:
                break
        if images:
            return images, dict(status='delivered_with_errors' if errors else 'delivered',
                delivered=[dict(diagnostic=row['id'], name=row['path'].name) for row in images], errors=errors)
        return [], dict(status='delivery_failed', delivered=[], errors=errors,
            next_action='Repair evidence delivery; do not infer bad geometry or regenerate from missing attachments')
    return [], dict(status='no_current_authorized_images', delivered=[], errors=errors)


def append_images(messages, state, role):
    images, receipt = collect(state, role)
    content = messages[1]['content']
    existing = {row.get('image_url') for row in content if row.get('type') == 'input_image' and isinstance(row.get('image_url'), str)}
    for row in images:
        message = image_message(row['path'])
        if message.get('image_url') in existing:
            continue
        content.append(dict(type='input_text', text='Verified diagnostic image ' + row['id'] + '/' + row['path'].name
            + '; actual attached pixels, not independent acceptance and not new experiment progress.'))
        content.append(message)
        existing.add(message.get('image_url'))
    content.append(dict(type='input_text', text=json.dumps(dict(diagnostic_media_delivery=receipt), ensure_ascii=False)))
    return messages
