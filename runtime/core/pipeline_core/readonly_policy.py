from pathlib import Path

from .storage import digest


POLICY = 'geometry_readonly_v1'
INSTRUCTIONS = '''INDEPENDENT GEOMETRY EVIDENCE LANE: A global resume_specialist with diagnosis_only=true may authorize read-only geometric
verification of a current retained artifact, including after local-edit allowance is exhausted. It is not
another edit or an automatic acceptance. Provide the real recovery_assessment (technical or geometric);
do not relabel geometric uncertainty as a technical failure. At most three computations per group; after
two groups with no new measured information, pause or make a supported responsibility decision. Generation,
geometry/pose edits and acceptance-program registration remain forbidden under a geometry_readonly grant.
This is separate from the existing technical recovery lane: its identical-program re-registration exception
does not apply to geometry_readonly. The existing technical and accepted-final-evidence lanes are unchanged.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), computations=3, uninformative_groups=2)


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Read-only geometry policy requires its exact frozen binding')
    return True


def enrich(messages, state):
    if not enabled(state):
        return messages
    import copy
    output = copy.deepcopy(messages)
    output[0]['content'] += '\n' + INSTRUCTIONS
    return output
