import os
from pathlib import Path
import sys

from common import digest, read, save


PRIOR = 'affine_capsule_ring_v1'
INPUTS = ('A_occluded.png', 'A_visible_white.png', 'A_visible_mask.png', 'occluder_mask.png', 'camera.json')


def capability_contract():
    return dict(operation='geometry_prior', stage='mm', parameters=dict(prior=PRIOR),
        supported='Orthographic, planar constant-width slotted strip with visible parallel edges and one rounded end',
        workflow='Review source MM; if structurally wrong, reject and cite it in a causal rework plan; run prior; review corrected/original comparison; existing global MM handoff',
        limits='No B/GT/CAD, no supplied hidden dimensions, no arbitrary primitive editing, no generation, no automatic acceptance',
        primary='nominal fixed before evaluation; shorter/longer are uncertainty diagnostics, not selectable by GT',
        failure='Preserve source, reject inapplicable/conflicting prior; do not repeat it or relax thresholds',
        validation='Independent CPU recomputation, visible-fit gates, full known-region conflicts, one material component/one slot, exact outside-mask RGB',
        provenance='Original native MM and prompt remain historical; A_completed now identifies a geometry-guided candidate',
        maturity='One known-case development example plus synthetic tests; not blind generalization or three-dimensional recovery')


def isolate(root):
    root = Path(root).resolve()
    inputs = {root / 'inputs' / name for name in INPUTS}
    inputs.add(root / 'inputs/mm_geometry_source.png')
    libraries = [(Path(sys.prefix) / 'lib').resolve(), (Path(sys.base_prefix) / 'lib').resolve(), Path('/usr/lib')]

    def guard(event, arguments):
        if event != 'open' or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        mode, flags = arguments[1:3]
        writing = (isinstance(mode, str) and any(flag in mode for flag in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            allowed = (path.is_relative_to(root / 'outputs/mm') or path.is_relative_to(root / 'inspection')
                or path.name in ('worker_result.json', 'worker_result.json.tmp', 'failure.json', 'failure.json.tmp') and path.parent == root)
        else:
            allowed = (path in inputs or path.is_relative_to(root / 'outputs/mm')
                or path.is_relative_to(root / 'inspection') or path == root / 'worker_result.json'
                or any(path.is_relative_to(directory) for directory in libraries))
        if not allowed:
            raise PermissionError('Geometry-prior file access denied: ' + str(path))

    sys.addaudithook(guard)


def load_inputs(root):
    import numpy as np
    from PIL import Image
    root = Path(root)
    observed = np.array(Image.open(root / 'inputs/A_occluded.png').convert('RGB'))
    visible_white = np.array(Image.open(root / 'inputs/A_visible_white.png').convert('RGB'))
    masks = []
    for name in ('occluder_mask.png', 'A_visible_mask.png'):
        pixels = np.array(Image.open(root / 'inputs' / name).convert('L'))
        if not np.isin(pixels, [0, 255]).all():
            raise ValueError('Binary observation masks required')
        masks.append(pixels == 255)
    mask, visible = masks
    if observed.shape[:2] != mask.shape or visible.shape != mask.shape or visible_white.shape != observed.shape:
        raise ValueError('Observation dimensions disagree')
    if (visible & mask).any():
        raise ValueError('Occluded pixels cannot be declared visible evidence')
    if max(mask.shape) > 1024 or not np.array_equal(observed[~mask], visible_white[~mask]):
        raise ValueError('Unsupported canvas or inconsistent protected observation')
    if read(root / 'inputs/camera.json').get('projection') != 'orthographic':
        raise ValueError('This prior requires explicit orthographic projection')
    source = root / 'inputs/mm_geometry_source.png'
    if not source.is_file():
        source = root / 'outputs/mm/geometry_prior/source.png'
    baseline = np.array(Image.open(source).convert('RGB'))
    hashes = {name: digest(root / 'inputs' / name) for name in INPUTS}
    hashes['source_mm'] = digest(source)
    return (observed, mask, visible, baseline), hashes


def infer(values):
    from tools.affine_slot_prior import make_candidates
    try:
        prediction, images = make_candidates(*values)
    except ValueError as error:
        prediction, images = dict(status='prior_rejected', reason=str(error)), {}
    nominal = prediction.get('candidates', {}).get('nominal', {})
    passed = (prediction['status'] == 'candidates_generated'
        and prediction['visible_fit']['applicable'] and nominal.get('recommended_for_inspection') is True
        and nominal.get('outside_mask_exact') is True)
    return prediction, images, bool(passed)


def execute(root, source):
    import numpy as np
    from PIL import Image
    root = Path(root)
    destination = root / 'outputs/mm/geometry_prior'
    if destination.exists():
        raise ValueError('Do not overwrite an existing geometry-prior trial')
    values, hashes = load_inputs(root)
    if not source or hashes['source_mm'] != source.get('image_sha256'):
        raise ValueError('Source MM does not match controller provenance')
    if digest(root / 'outputs/mm/A_completed.png') != hashes['source_mm']:
        raise ValueError('Copied MM differs from source')
    destination.mkdir()
    (destination / 'source.png').write_bytes((root / 'inputs/mm_geometry_source.png').read_bytes())
    prediction, images, passed = infer(values)
    for name, image in images.items():
        Image.fromarray(image).save(destination / (name + '.png'))
    selected = images['nominal'] if passed else values[3]
    if passed:
        Image.fromarray(selected).save(root / 'outputs/mm/A_completed.png')
        alpha = (selected.min(2) < 245).astype(np.uint8) * 255
        Image.fromarray(np.dstack([selected, alpha])).save(root / 'outputs/mm/A_completed_rgba.png')
    result = dict(schema=1, prior=PRIOR, source=source, input_hashes=hashes, prediction=prediction,
        selected='nominal' if passed else 'source_unchanged', eligible=passed,
        original_native_and_prompt_retained=True, independent_inspection_required=True,
        GT_used=False, B_used=False, generator_called=False, hidden_length_confirmed=False)
    save(destination / 'result.json', result)
    save(root / 'worker_result.json', dict(completed=True, result=dict(geometry_prior=PRIOR,
        eligible=passed, selected=result['selected'], generation=False, automatic_acceptance=False)))


def inspect(root, expected_source=None):
    import numpy as np
    from PIL import Image, ImageDraw
    root = Path(root)
    destination = root / 'outputs/mm/geometry_prior'
    record = read(destination / 'result.json')
    values, hashes = load_inputs(root)
    observed, mask, visible, baseline = values
    prediction, images, passed = infer(values)
    completed = np.array(Image.open(root / 'outputs/mm/A_completed.png').convert('RGB'))
    rgba = np.array(Image.open(root / 'outputs/mm/A_completed_rgba.png').convert('RGBA'))
    expected = images.get('nominal', baseline) if passed else baseline
    source_matches = (record.get('input_hashes') == hashes
        and record.get('source', {}).get('image_sha256') == hashes['source_mm']
        and digest(destination / 'source.png') == hashes['source_mm'])
    if expected_source is not None:
        source_matches = source_matches and record.get('source') == expected_source
    checks = dict(worker_completed=read(root / 'worker_result.json').get('completed') is True,
        source_and_inputs_verified=source_matches,
        registered_prior=record.get('prior') == PRIOR,
        geometric_prior_applicable=passed,
        nominal_not_posthoc_selected=record.get('selected') == 'nominal' and record.get('eligible') is True,
        independent_candidate_matches=np.array_equal(completed, expected),
        visible_RGB_unchanged=completed.shape == observed.shape and np.array_equal(completed[~mask], observed[~mask]),
        rgba_matches=rgba.shape == (*completed.shape[:2], 4) and np.array_equal(rgba[:, :, :3], completed)
            and np.array_equal(rgba[:, :, 3], (completed.min(2) < 245).astype(np.uint8) * 255))
    checks['native_MM_provenance_canvas'] = Image.open(root / 'outputs/mm/output_native.png').size == (1024, 1024)
    edit_mask = np.array(Image.open(root / 'outputs/mm/edit_mask.png').convert('L')) >= 128
    checks['edit_mask_is_original_occlusion'] = np.array_equal(edit_mask, mask)
    for name, pixels in images.items():
        path = destination / (name + '.png')
        checks['independent_' + name + '_matches'] = path.is_file() and np.array_equal(np.array(Image.open(path).convert('RGB')), pixels)
    checks = {key: bool(value) for key, value in checks.items()}
    output = root / 'inspection'
    output.mkdir(exist_ok=True)
    panels = [('Observed', observed), ('Original MM', baseline), ('Geometry nominal' if passed else 'Prior rejected; source unchanged', completed)]
    canvas = Image.new('RGB', (384 * len(panels), 426), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    for index, (label, pixels) in enumerate(panels):
        image = Image.fromarray(pixels)
        image.thumbnail((380, 380))
        canvas.paste(image, (index * 384 + (384 - image.width) // 2, 42 + (380 - image.height) // 2))
        draw.text((index * 384 + 8, 14), label, fill='black')
    canvas.save(output / 'geometry_prior_comparison.png')
    Image.fromarray(completed).save(output / 'MM.png')
    evidence = dict(geometry_prior=PRIOR, source=record.get('source'), independently_recomputed=prediction,
        selected=record.get('selected'), length_uncertainty='Nominal MM extent plus/minus half projected cap radius; not GT-selected',
        source_prompt_is_historical=True, generated_output_is_not_review_acceptance=True,
        hidden_shape_recovery_proven=False, B_used=False, GT_used=False)
    return dict(hard_pass=all(checks.values()), checks=checks, evidence=evidence,
        media=[str(output / 'geometry_prior_comparison.png'), str(output / 'MM.png')],
        automatic_acceptance=False, GT_used=False)
