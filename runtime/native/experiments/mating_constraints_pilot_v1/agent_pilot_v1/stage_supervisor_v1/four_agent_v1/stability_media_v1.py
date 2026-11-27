from pathlib import Path

from common import digest
from interface_access import b_available
from body_partner_evidence_v1 import image_message


def diagnostic_images(state, role):
    if role not in ('mm', 'trellis', 'assembly', 'global'):
        return []
    scope = state.scope()
    assembly_access = b_available(state, 'assembly')
    for diagnostic in reversed(state.data.get('diagnostics', [])):
        owner = diagnostic.get('owner')
        if (diagnostic.get('status') != 'completed' or diagnostic.get('scope') != scope
                or (owner != role and not (role == 'global' and owner == 'assembly' and assembly_access))
                or (diagnostic.get('B_available') and not (role in ('assembly', 'global') and assembly_access))):
            continue
        directory = state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox'
        images = []
        for name in diagnostic.get('findings', {}).get('media', []):
            if not isinstance(name, str):
                continue
            relative = Path(name)
            if relative.is_absolute():
                if not relative.is_relative_to('/work'):
                    continue
                relative = Path('work') / relative.relative_to('/work')
            if (relative.parts[:1] != ('work',) or '..' in relative.parts
                    or relative.suffix.lower() not in ('.png', '.jpg', '.jpeg')):
                continue
            path = directory / relative
            if (not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink()
                    or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024
                    or diagnostic.get('artifact_files', {}).get(relative.as_posix()) != digest(path)):
                continue
            if path not in [row['path'] for row in images]:
                images.append(dict(id=diagnostic['id'], path=path, historical=diagnostic.get('historical_attempts', [])))
            if len(images) == 4:
                break
        if images:
            return images
    return []


def append_images(messages, state, role):
    for row in diagnostic_images(state, role):
        messages[1]['content'].append(dict(type='input_text', text=(
            'Verified diagnostic image ' + row['id'] + '/' + row['path'].name
            + '; scratch-work visualization, not independent acceptance. Historical attempts: '
            + str(row['historical']) + '. Reading this is not new experimental progress.')))
        messages[1]['content'].append(image_message(row['path']))
    return messages
