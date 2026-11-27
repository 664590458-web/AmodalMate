import copy
from pathlib import Path

from common import HERE, digest, object_hash, read, save
from request_content_schema_v1 import Controller as SchemaController, initialize_schema
from stage_workflow_v1 import State


POLICY = 'completion_uncertainty_v1'
INSTRUCTIONS = '''Evidence-based completion review for all four v1 roles:
Hidden GT is unavailable. An occluded detail not supported by visible input is UNKNOWN, not proven absent or fabricated. Do not label hidden fasteners, markings, seams or other plausible details as defects solely because they were not visible. A model-authored prompt, prior review or historical method is not independent evidence of their absence. This policy supersedes older review/memory wording that equates unsupported hidden details with errors, without rewriting historical evidence.
Interpret body_consistency and target_intent as coherent continuation of observed body structure and compatibility with actual task requirements, NOT proof of hidden GT fidelity. When the body is usable and existing hard checks pass, unknown details alone must not set either verdict false, trigger regeneration, or block the existing global handoff. Record the uncertainty briefly in the existing review reason; the global agent may carry it in the existing task_card.uncertain during its ordinary handoff. Do not introduce another approval, mandatory diagnostic, or proof-of-absence step. The specialist still reviews the actual image; no result is automatically accepted.
Separate uncertainty from a specific observable contradiction: changed protected pixels, a disconnected or missing supported body, incompatible continuation of visible edges, or a concrete blockage of an observed required opening can warrant targeted rework. Identify the current evidence and actual usability impact; a speculative risk that a hidden detail might affect a later stage is not such evidence. Uncertainty is not a pass for failed hard checks or for every visually implausible completion.
TRELLIS, assembly and global must preserve this distinction. UNKNOWN is not a cleanup target or deletion permission. Do not remove an uncertain feature just because it resembles hardware, is not visible in the occluded input, or differs from a preferred simple shape. Actual mesh defects or measured A/B incompatibility can justify later action under the existing permissions and review, without proving the original hidden feature was absent. Use B only at its existing downstream access boundary.
Keep protected RGB, B/GT isolation, source hashes, mesh validity, collision/contact/export thresholds, resource limits and the existing specialist/global reviews unchanged. Continue supported stages without claiming GT recovery. Do not force an old rejected or numerically failed artifact to pass; historical results require an explicit new review under a separately bound run. No new agent, manual geometric solution, or prewritten generation prompt is supplied.'''
FILES = ('completion_uncertainty_v1.py', 'run_completion_uncertainty_v1.py',
         'ops/launch_completion_uncertainty_v1.py', 'ops/confirmed_uncertainty_v1.py',
         'protocols/completion_uncertainty_v1.md')


def policy_binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS),
                unknown_detail_is_not_defect=True, unknown_detail_authorizes_deletion=False,
                automatic_acceptance=False, workflow_version='v1')


class Controller(SchemaController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Completion uncertainty policy must be explicitly frozen')
        super().__init__(directory)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen completion uncertainty policy changed')
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages


def initialize_uncertainty(initializer, *args, **kwargs):
    def initialize_base():
        directory = Path(initializer(*args, **kwargs))
        state = State(directory)
        if (state.data['status'] != 'active' or POLICY in state.spec
                or any(state.data.get(key) for key in
                       ('attempts', 'transactions', 'diagnostics', 'events', 'retrievals', 'task_cards'))):
            raise ValueError('Initialization-only: do not upgrade an existing run')
        return directory

    directory = initialize_schema(initialize_base)
    state = State(directory)
    state.spec[POLICY] = policy_binding()
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
