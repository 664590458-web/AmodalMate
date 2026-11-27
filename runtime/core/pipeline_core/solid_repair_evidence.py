import copy
from pathlib import Path

from .storage import digest, read, save


COMPARISON = 'outputs/solid_repair_final/repair_comparison.json'
IMAGES = tuple('outputs/solid_repair_final/repair_' + name + '.png' for name in ('shaded', 'silhouette'))


def render(root, source):
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation
    from common import PROJECT, load
    from . import solid_authored as policy, solid_preparation as preparation
    from .solid_preparation_worker import load_mesh
    renderer = load('solid_repair_preview_renderer', PROJECT / 'experiments/interface_batch_v2/scripts/geometry.py')
    before, after = load_mesh(root / policy.REPAIR_INPUT), load_mesh(root / preparation.OUTPUT)
    lower = np.minimum(before[0].min(0), after[0].min(0))
    upper = np.maximum(before[0].max(0), after[0].max(0))
    center, span = (lower + upper) / 2, float(np.linalg.norm(upper - lower) * 1.15)
    if not np.isfinite(span) or span <= 0:
        raise ValueError('Invalid current-solid comparison bounds')
    cameras = [dict(frame=Rotation.from_euler('xyz', angles, degrees=True).as_matrix().tolist(),
        center_mm=center.tolist(), span_mm=span, resolution=384)
        for angles in ([0, 0, 0], [0, 90, 0], [25, 35, 0])]
    boards = [Image.new('RGB', (1152, 832), 'white') for _ in IMAGES]
    for row, (label, mesh) in enumerate((('BEFORE repair input ' + source['attempt'], before), ('AFTER repaired solid', after))):
        for board in boards:
            ImageDraw.Draw(board).text((8, row * 416 + 8), label, fill='black')
        for column, camera in enumerate(cameras):
            pixels, indices, depth = renderer.render(*mesh, camera)
            silhouette = np.full_like(pixels, 255)
            silhouette[indices >= 0] = 0
            for board, values in zip(boards, (pixels, silhouette)):
                board.paste(Image.fromarray(values), (column * 384, row * 416 + 32))
    for name, board in zip(IMAGES, boards):
        board.save(root / name)
    record = dict(policy=policy.binding(), repair_source=source,
        source_sha256=digest(root / policy.REPAIR_INPUT), result_sha256=digest(root / preparation.OUTPUT),
        cameras=cameras, images={name: digest(root / name) for name in IMAGES},
        coordinate_units='native; identical before/after frame and scale', automatic_acceptance=False)
    save(root / COMPARISON, record)
    return record


def source_for(attempt):
    record = (attempt or {}).get('receipt', {}).get('evidence', {}).get('solid_preparation', {})
    return record.get('proposal', {}).get('repair_source')


def comparison(state, attempt):
    from PIL import Image
    from . import solid_authored as policy, solid_preparation as preparation
    from .contracts import contained_file
    from .diagnostic_delivery import DeliveryError
    try:
        source = source_for(attempt)
        if not source:
            raise ValueError('No current-solid repair source')
        policy.verify_source(state, source)
        root = Path('attempts') / attempt['id'] / 'workspace/cases' / state.spec['case_id']
        path = contained_file(state.directory, root / COMPARISON)
        files = attempt['files']
        if digest(path) != files.get(COMPARISON):
            raise ValueError('Repair comparison changed')
        record = read(path)
        if (record['policy'] != policy.binding() or record['repair_source'] != source
                or record['source_sha256'] != source['mesh_sha256']
                or record['result_sha256'] != files.get(preparation.OUTPUT)
                or set(record['images']) != set(IMAGES)):
            raise ValueError('Repair comparison source/result binding changed')
        for name, expected in [(policy.REPAIR_INPUT, source['mesh_sha256']),
                (preparation.OUTPUT, record['result_sha256']), *record['images'].items()]:
            if files.get(name) != expected or digest(contained_file(state.directory, root / name)) != expected:
                raise ValueError('Repair comparison asset changed: ' + name)
        images = [contained_file(state.directory, root / name) for name in IMAGES]
        for image in images:
            with Image.open(image) as opened:
                opened.verify()
        return record, images
    except (ValueError, KeyError, OSError, TypeError) as error:
        raise DeliveryError('Solid repair comparison evidence fault: ' + str(error)) from error


def before_review(state, role, action, arguments):
    from .solid_authored import enabled
    if not enabled(state.spec):
        return
    specialist = role == 'trellis' and action == 'review_stage' and arguments.get('stage') == 'solid'
    global_handoff = role == 'global' and action == 'approve_handoff' and (state.data.get('pending') or {}).get('stage') == 'solid'
    attempt = state.latest('solid')
    if (specialist or global_handoff) and source_for(attempt):
        comparison(state, attempt)


def enrich(messages, state, role):
    from . import solid_authored as policy, solid_preparation as preparation
    if not policy.enabled(state.spec) or not preparation.active(state) or role not in ('trellis', 'global'):
        return messages
    import diagnostic_delivery_v1 as media
    output = copy.deepcopy(messages)
    instructions = preparation.INSTRUCTIONS.replace(
        'All new proposals start from the current accepted cleanup, never a degraded previous solid.',
        'Default preparation starts from accepted cleanup. For operation=novel the agent may instead '
        'select the bound current solid as a repair input, without accepting its defects.').replace(
        'Local repairs use source IDs and an explicit region.',
        'Default route=local repairs use source IDs and an explicit region.').replace(
        'Added triangles must be individually proposed using\nexisting boundary vertices.',
        'For default route=local, added triangles must be individually proposed using existing boundary vertices. '
        'For novel, use evidence-grounded sandbox code with independent result inspection.')
    output[0]['content'] = output[0]['content'].replace(preparation.INSTRUCTIONS, instructions)
    output[0]['content'] += '\n\n' + policy.INSTRUCTIONS
    attempt = state.latest('solid')
    if not source_for(attempt):
        return output
    record, images = comparison(state, attempt)
    content = [dict(type='input_text', text=media.json.dumps(dict(solid_repair_comparison=record,
        review='Use existing solid_comparison checks for BOTH cleanup/result and repair-input/result. '
            'Top is the actual selected repair input, not an accepted model; bottom is the new result.')))]
    existing = {part.get('image_url') for message in output if isinstance(message.get('content'), list)
        for part in message['content'] if part.get('type') == 'input_image'}
    for image in images:
        part = media.image_message(image)
        if part['image_url'] not in existing:
            content.append(part)
            existing.add(part['image_url'])
    output.append(dict(role='user', content=content))
    return output
