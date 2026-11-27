import copy
from pathlib import Path

from common import HERE, digest, object_hash, read, save
from acceptance_reuse_v1 import Controller as ReuseController, initialize_reuse


POLICY = 'trellis_shape_review_v1'
FILES = ('trellis_shape_review_v1.py', 'run_trellis_shape_review_v1.py',
    'ops/launch_trellis_shape_review_v1.py', 'ops/confirmed_trellis_shape_review_v1.py',
    'protocols/trellis_shape_review_v1.md')
INSTRUCTIONS = '''TRELLIS main-shape review, still four-role v1:
Relaxed detail/precision requirements do NOT relax main-shape review. Compare the actual accepted MM image, observed A and current mesh views already supplied in inspection. MM is the intended overall-shape reference, not hidden GT; observed A remains evidence where MM is uncertain. Check gross silhouette and proportions, main wall/plane directions, and the arrangement of supported openings and recesses. Same object category, finite/watertight mesh, or a plausible eventual fit is NOT sufficient evidence of body_consistency.
First distinguish camera/orientation differences from actual shape differences. Different native axes or unregistered views are not shape defects; do not infer exact dimensions or pixel error from them. If the existing views are ambiguous, request a targeted view/diagnosis through existing tools only when needed, not a mandatory new step.
In the existing review_stage.reason, briefly state the main structure compared, any material discrepancy and its visual evidence, and why the discrepancy is acceptable or needs rework. No new form, numeric similarity threshold, fixed proportion/material budget, or extra approval is required. For a supported major contradiction (e.g. strong taper of an otherwise straight-sided body, twisted walls, large spurious structure, or closure/loss of a supported opening), set body_consistency=false; use target_intent=false as well only when task intent is contradicted. At solid review apply the same standard through material_structure, including changes introduced by processing. Do not pass a major discrepancy merely because it is still a housing or because assembly could repair it later.
Minor roughness, rounded edges, small uncertain details and modest proportion differences may pass with a brief explanation when the main structure remains consistent and hard checks pass. Hidden/back-side details remain UNKNOWN, not proven absent and not deletion targets. The same category alone is too weak, but exact MM/GT reconstruction is not required. Later B-guided dimensional/interface adaptation remains allowed; do not use this upstream review to restore a rigid original-proportion gate downstream.
After a justified rejection, the TRELLIS agent chooses supported repair or targeted regeneration under the existing permissions and budgets. Cite the current attempt/diagnostic evidence, the discrepancy, changed action and expected shape check in the existing rework plan. Existing visual evidence can establish the issue without an extra mandatory diagnostic. No identical or seed-only reroll is newly authorized: use the exposed executor parameter contract. Inspect the new result and compare the same main structure against MM and the prior candidate using available history; newer is not automatically better. Do not force a pass when budget is exhausted; use the existing escalation/pause path.
Global: during the existing TRELLIS/solid handoff, check this shape-comparison reasoning and supplied evidence. If a major mismatch was explicitly deferred downstream or the comparison is missing, ask TRELLIS to resolve it through the existing consultation/rollback path rather than accepting on mesh validity alone. No additional approval round. Preserve B/GT isolation, hard numeric checks, unchanged review tokens, role ownership, resource limits and historical reviews. This is qualitative agent judgment, not automatic shape certification.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        main_shape_reference='accepted_MM_and_observed_A', review='existing_qualitative_review',
        new_numeric_thresholds=False, additional_approval=False, sampling_permissions_changed=False)


class Controller(ReuseController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('TRELLIS shape review requires explicit new-run initialization')
        super().__init__(directory)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen TRELLIS shape review policy changed')
        messages = copy.deepcopy(super().snapshot(role))
        if role in ('trellis', 'global'):
            messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages


def initialize_shape_review(initializer, *args, keep_debug=False, **kwargs):
    def initialize_base():
        directory = Path(initializer(*args, **kwargs))
        spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
        if (state.get('status') != 'active' or POLICY in spec
                or any(state.get(key) for key in
                       ('attempts', 'transactions', 'diagnostics', 'events', 'retrievals', 'task_cards'))):
            raise ValueError('Initialization-only: never upgrade a started or historical run')
        return directory

    directory = Path(initialize_reuse(initialize_base, keep_debug=keep_debug))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
