from pathlib import Path

from PIL import Image

from common import digest, read
from diagnostic_delivery_v1 import explicit_references
from interface_access import b_available


MAX_IMAGES = 8


def trusted_partner(state, diagnostic):
    basis = diagnostic.get('dependency_basis', {})
    return (basis.get('kind') == 'trusted_B_local_inspection'
        and basis.get('B_files') == read(state.directory / 'inputs.json').get('B'))


def resolve_image(state, diagnostic, name):
    relative = Path(name)
    if diagnostic.get('dependency_basis', {}).get('kind') == 'trusted_B_local_inspection':
        root = state.directory / 'diagnostics' / diagnostic['id'] / 'workspace/cases' / state.spec['case_id']
        if Path(diagnostic.get('root', '')) != root:
            raise ValueError('workspace_binding_changed')
        if relative.is_absolute():
            if not relative.is_relative_to(root):
                raise ValueError('unauthorized_path')
            relative = relative.relative_to(root)
        expected = diagnostic.get('dependency_artifacts', {})
        allowed_prefix = 'B_inspection'
    else:
        root = state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox'
        if relative.is_absolute() and relative.is_relative_to('/work'):
            relative = Path('work') / relative.relative_to('/work')
        expected = diagnostic.get('artifact_files', {})
        allowed_prefix = 'work'
    path = root / relative
    if (relative.is_absolute() or relative.parts[:1] != (allowed_prefix,) or '..' in relative.parts
            or relative.suffix.lower() not in ('.png', '.jpg', '.jpeg')
            or not path.resolve().is_relative_to(root.resolve())
            or any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(state.directory))):
        raise ValueError('unauthorized_path')
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('missing_or_oversized')
    if expected.get(relative.as_posix()) != digest(path):
        raise ValueError('artifact_hash_mismatch')
    with Image.open(path) as image:
        image.verify()
    return path


def collect(state, role):
    from full_current_context_v1 import ACTIVE
    if role not in ('mm', 'trellis', 'assembly', 'global'):
        return [], dict(status='not_authorized', delivered=[], errors=[])
    allowed_b = role in ('assembly', 'global') and b_available(state, 'assembly')
    explicit = explicit_references(state)
    rows = list(reversed(state.data.get('diagnostics', [])))
    rows.sort(key=lambda row: row['id'] not in explicit)
    images, errors, deferred, seen, eligible = [], [], [], set(), set()
    for diagnostic in rows:
        owner = diagnostic.get('owner')
        partner = trusted_partner(state, diagnostic) if diagnostic.get('B_available') and allowed_b else False
        if (diagnostic.get('status') != 'completed'
                or diagnostic.get('scope') != state.scope() and not partner
                or diagnostic.get('B_available') and not allowed_b
                or diagnostic.get('dependency_basis', {}).get('kind') == 'trusted_B_local_inspection' and not partner):
            continue
        if not (owner == role or role == 'global' and
                (owner == 'assembly' and allowed_b or owner in ('mm', 'trellis') and diagnostic['id'] in explicit)):
            continue
        eligible.add(diagnostic['id'])
        findings = diagnostic.get('findings', {})
        declared = [name for key in ('media', 'images') if isinstance(findings.get(key), list)
            for name in findings[key] if isinstance(name, str)]
        for name in dict.fromkeys(declared):
            if len(images) >= MAX_IMAGES and not ACTIVE.get():
                deferred.append(dict(diagnostic=diagnostic['id'], name=Path(name).name, reason='image_envelope_limit'))
                continue
            try:
                path = resolve_image(state, diagnostic, name)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                errors.append(dict(diagnostic=diagnostic['id'], name=Path(name).name, reason=str(error)[:160]))
                continue
            if path not in seen:
                images.append(dict(id=diagnostic['id'], path=path))
                seen.add(path)
    delivered = [dict(diagnostic=row['id'], name=row['path'].name) for row in images]
    delivered_ids = {row['id'] for row in images}
    return images, dict(status=('delivered_with_errors' if errors else 'delivered') if images else
        ('delivery_failed' if errors else 'no_current_authorized_images'), delivered=delivered, errors=errors,
        deferred=deferred, requested_current_missing=sorted((explicit & eligible) - delivered_ids),
        scope='current authorized diagnostics and hash-bound immutable B inspections', new_experiment_progress=False)
