from collections import Counter
import math
from pathlib import Path

from .storage import digest


POLICY = 'simple_interface_occlusion_ten_v1'


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def validate(configuration, selection):
    if POLICY not in configuration:
        return False
    if configuration[POLICY] != binding():
        raise ValueError('Simple-ten selection policy binding changed')
    if selection.get('user_confirmed') is not True:
        raise ValueError('User confirmation of exact previews is required before batch creation')
    cases = selection['cases']
    if (len(cases) != 10 or len({row['source_joint'] for row in cases}) != 10
            or Counter(row['group'] for row in cases) != {'small':4, 'medium':4, 'full':2}):
        raise ValueError('Exactly ten distinct cases with 4/4/2 interface occlusion are required')
    bodies = [row[key] for row in cases for key in ('body_a', 'body_b')]
    if len(set(bodies)) != 20:
        raise ValueError('Simple-ten cases must not share source bodies')
    for row in cases:
        coverage = row['interface_coverage']
        whole = row['object_coverage']
        if (row['split'] not in ('test','mix_test') or type(coverage) not in (float,int)
                or not math.isfinite(coverage) or type(whole) not in (float,int)
                or not math.isfinite(whole) or not 0 < whole < 1):
            raise ValueError('Invalid source split or occlusion measurements')
        valid = .1 <= coverage <= .3 if row['group'] == 'small' else .5 <= coverage <= .8 if row['group'] == 'medium' else coverage == 1
        if not valid:
            raise ValueError('Interface coverage is outside its approved group')
    return True
