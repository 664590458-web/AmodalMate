import os
from pathlib import Path
import shutil

from .storage import digest


POLICY = 'assembly_numerics_v1'
SOURCE = Path(__file__).with_name('assembly_numerics.py')


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), helper_sha256=digest(SOURCE))


def enabled(spec):
    if POLICY not in spec:
        return False
    if spec[POLICY] != binding():
        raise ValueError('Frozen assembly numeric helper changed')
    return True


def contract(spec):
    if not enabled(spec):
        return None
    return dict(path='/input/assembly_numerics.py', sha256=spec[POLICY]['helper_sha256'],
        available_in='Registered acceptance sandbox, including existing blind-frame preflight',
        imports="import sys; sys.path.insert(0, '/input'); from assembly_numerics import unique_closed_endpoint, circle_fit_2d, angle_degrees",
        functions=dict(unique_closed_endpoint='Ordered contour; removes only the repeated final sample. Default closure_tolerance=0; any positive numerical tolerance must be explicitly justified.',
            circle_fit_2d='Centered/scaled least squares on 2D samples after repeated endpoint removal; returns center,radius.',
            angle_degrees='Stable atan2 of normalized cross/dot. unoriented=True only for equivalent axis directions; normals remain oriented.'),
        permission='Explicit agent use only; does not register, certify, relax intervals or select geometry.',
        numerical_failure='Failed frame invariance is not proof of a geometry defect; inspect failed metric values and supporting faces before changing geometry.')


def stage_inputs(spec, inputs, directory):
    if not enabled(spec):
        return inputs
    target = directory / 'numeric_inputs'
    target.mkdir()
    for source in inputs.iterdir():
        if source.is_symlink() or not source.is_file() or source.name == SOURCE.name:
            raise ValueError('Unexpected acceptance input entry')
        os.link(source, target / source.name)
    shutil.copyfile(SOURCE, target / SOURCE.name)
    if digest(target / SOURCE.name) != spec[POLICY]['helper_sha256']:
        raise ValueError('Numeric helper staging failed')
    return target
