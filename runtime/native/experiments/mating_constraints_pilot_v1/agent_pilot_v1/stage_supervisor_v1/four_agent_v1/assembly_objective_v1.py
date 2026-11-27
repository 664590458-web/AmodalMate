from contextlib import contextmanager
from contextvars import ContextVar
import math
from pathlib import Path

import numpy as np

from common import HERE, digest, read


KEY = 'assembly_objective_v1'
DEMO = 'relation_demo'
STRICT = 'precision'
ACTIVE = ContextVar(KEY, default=None)


def binding(mode=DEMO):
    if mode not in (DEMO, STRICT):
        raise ValueError('Unknown assembly objective: ' + str(mode))
    return dict(version=KEY, mode=mode, max_overlap_fraction=0.01,
        contact_gap_fraction=0.05, reference_volume='smaller_complete_solid',
        reference_length='smaller_selected_interface_diameter',
        semantic_review_required=True, precise_fit_certified=False)


def validate(record):
    if record is None:
        return None
    if not isinstance(record, dict) or record != binding(record.get('mode')):
        raise ValueError('Assembly objective must match the explicitly frozen policy')
    return record


def is_demo(record=None):
    record = ACTIVE.get() if record is None else validate(record)
    return bool(record and record['mode'] == DEMO)


@contextmanager
def scope(record):
    token = ACTIVE.set(validate(record))
    try:
        yield
    finally:
        ACTIVE.reset(token)


def worker_binding(settings):
    if KEY not in settings:
        if any(name in settings for name in ('assembly_objective_run', 'assembly_objective_spec_sha256')):
            raise ValueError('Incomplete assembly objective provenance')
        return None
    run = Path(settings.get('assembly_objective_run', ''))
    if run.is_symlink() or run.resolve().parent != (HERE / 'runs').resolve():
        raise ValueError('Assembly objective requires a bound local run')
    if digest(run / 'spec.json') != settings.get('assembly_objective_spec_sha256'):
        raise ValueError('Assembly objective specification changed')
    record = validate(read(run / 'spec.json').get(KEY))
    if record != settings[KEY]:
        raise ValueError('Worker objective differs from the frozen run')
    return record


def worker_settings(state):
    if KEY not in state.spec:
        return {}
    return {KEY: validate(state.spec[KEY]), 'assembly_objective_run': str(state.directory),
        'assembly_objective_spec_sha256': digest(state.directory / 'spec.json')}


def volume_limit(moving_volume, fixed_volume, strict_limit):
    if not is_demo():
        return strict_limit
    volumes = [float(moving_volume), float(fixed_volume)]
    if not all(math.isfinite(volume) and volume > 0 for volume in volumes):
        raise ValueError('Relation demonstration requires finite positive solid volumes')
    reference = min(volumes)
    return max(strict_limit, ACTIVE.get()['max_overlap_fraction'] * reference)


def contact_limit(moving_points, fixed_points, strict_limit):
    if not is_demo():
        return strict_limit
    lengths = []
    for points in (moving_points, fixed_points):
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
            raise ValueError('Relation demonstration requires valid current interface support')
        length = float(np.linalg.norm(np.ptp(values, axis=0)))
        if not math.isfinite(length):
            raise ValueError('Relation demonstration requires finite interface dimensions')
        lengths.append(length)
    return max(strict_limit, ACTIVE.get()['contact_gap_fraction'] * min(lengths))


def annotate(document, record):
    if not record or not is_demo(record):
        return document
    document.update(assembly_objective=DEMO, precise_fit_certified=False,
        precision_collision_is_advisory=True, objective_policy=record,
        acceptance_level='relation_demo_pending_goal_review' if document.get('passed') else 'failed')
    return document


INSTRUCTIONS = '''USER-AUTHORIZED ASSEMBLY OBJECTIVE: RELATION DEMONSTRATION, NOT PRECISION FIT.
This explicit objective supersedes inherited precision-only assembly instructions for this run, not role isolation or evidence rules.
Show the intended A/B connection, correct mating interfaces, plausible orientation and relative placement. Require actual images,
measured connection-specific relations and global goal review. Collision freedom alone is never proof of the correct relationship.
Minor overlap and contact gaps are allowed. The frozen coarse guard permits overlap up to 1% of the smaller complete solid volume
(with the legacy 1e-6 mm3 numerical floor), and contact gap up to 5% of the smaller selected interface bounding-box diagonal
(with the legacy .001 mm floor). These are demonstration guards, not manufacturing tolerances or tunable agent parameters.
Clearly separated/disconnected parts, gross penetration, wrong mating interfaces and visibly wrong orientation remain unacceptable.
Author scale-aware requirements for relation identity, approximate centering/orientation and engagement, with counterexamples that
break the intended relation. Do not impose micron-level clearance, exact radius equality, zero collision, strength or motion-path
certification. Do not repair or regenerate solely to remove an allowed advisory overlap or gap. Preserve the body and its intent.
All rigid-pose, immutable-B, source-binding, export-reload, body-preservation, measurement-integrity and targeted relation controls remain.
full_B_collision now means the declared gross-interference guard in this mode; raw collision volume remains in the report.
The result is relation_demo only, never precision-fit/manufacturing/motion certification. Existing strict-run results are unchanged.'''
