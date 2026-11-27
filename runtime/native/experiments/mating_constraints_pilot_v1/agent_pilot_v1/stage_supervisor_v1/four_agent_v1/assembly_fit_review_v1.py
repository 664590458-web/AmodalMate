import copy
from pathlib import Path

from common import HERE, digest, object_hash, read, save
import stage_workflow_v1 as workflow


POLICY = 'assembly_fit_review_v1'
INSTRUCTIONS = '''User-authorized v1 B-guided assembly with qualitative structure review:
The generated A is an adjustable initial estimate, not a dimensionally authoritative original or hidden ground truth. The objective is a correct, recognizable A/B assembly, not exact recovery of A's initial proportions. Use complete B only at its existing downstream permission boundary to guide A's interface and necessary cross-section/proportion adaptation. A rectangular sleeve may become wider or thicker while remaining the same sleeve. Moving its walls or changing its external section is not, by itself, structural damage. Do not require the original aspect ratio, world-position material occupancy, or exact generated silhouette to remain unchanged.
The numeric material-budget / fixed-location structure-contract gate is DISABLED in this run. Do not submit or request repair_plan.structure_contract, max_removed_mm3, max_added_mm3, surface-displacement budgets, finite-volume retention proofs or structure preflight. Do not invent replacement percentage caps. Missing native-A/image registration or unmeasured GT fidelity is not a prerequisite for attempting B-guided assembly. Those are optional restoration evaluations, not assembly vetoes. This overrides older material-budget preservation guidance and older memory wording for this run, without rewriting historical findings.
Keep the existing concise cause/change/preserve/validation proposal and edit-region review, not another approval round. Use it to state what needs adapting to B and which meaningful body, wall and opening features should remain, without numerical material budgets. The region may cover the entire supported section that needs to move; it is not automatically restricted to a tiny interface patch. Supported anisotropic section changes belong to repair, not a recalibration of camera/unit scale. Do not keep requesting diagnostic proofs when the B mismatch and intended adaptation are already understood. Execute the candidate, do only the existing brief repair review, then assemble and judge the actual result.
Use the actual before/after meshes, current multiview images and assembled interface to make a qualitative judgment: is the interface relationship plausible, is the intended body/opening still present, and is there an evident break, blockage, missing wall or unrelated destructive change? In repair_assessment.preservation and comparison.structure, 'preserved' means the meaningful structure remains recognizable and usable, NOT unchanged dimensions or original-position material retention. If the images do not expose a specific concern, request the relevant additional view or section, not a generic proof of all original dimensions. After accepted repair, proceed directly to assembly; do not add a nonexistent repair handoff. Global confirms the result using the existing final handoff.
Unchanged B, source provenance, current evidence/role permissions, approved code and edit scope, mesh validity, existing collision/contact/rigid-pose/export checks, and actual visual review remain in place. Never label failed collision as passed or replace A with an unrelated easy-to-fit shape. Do not change numeric thresholds to approve an outcome. Normal floating-point roundoff follows the existing policy. A qualitative visual approval is not an unperformed quantitative or GT-restoration certification; report those conclusions separately. No developer-selected geometry or pose is supplied by this policy.'''


def policy_binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS),
        material_budget_gate=False, structure_review='agent_qualitative_after_execution',
        dimensional_ground_truth='not_the_generated_A', workflow_version='v1')


class Controller(workflow.Controller):
    def __init__(self, directory):
        spec = read(Path(directory) / 'spec.json')
        if spec.get(POLICY) != policy_binding() or spec.get('structure_protection_v1') is not False:
            raise ValueError('Use this entry only for explicitly initialized assembly_fit_review_v1 runs')
        super().__init__(directory)

    def snapshot(self, role):
        if (self.state.spec.get(POLICY) != policy_binding()
                or self.state.spec.get('structure_protection_v1') is not False):
            raise ValueError('Frozen B-guided assembly review policy changed')
        messages = super().snapshot(role)
        if role in ('assembly', 'global'):
            messages = copy.deepcopy(messages)
            messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages


def initialize_fit_review(initializer, *args, **kwargs):
    def initialize_base():
        directory = Path(initializer(*args, **kwargs))
        state = workflow.State(directory)
        if POLICY in state.spec:
            raise ValueError('Initialization-only: do not upgrade or reinitialize an existing run')
        return directory

    directory = workflow.initialize_workflow(initialize_base)
    state = workflow.State(directory)
    state.spec.update({POLICY: policy_binding(), 'structure_protection_v1': False})
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for name in ('assembly_fit_review_v1.py', 'run_fit_review_v1.py',
            'ops/launch_fit_review_v1.py', 'protocols/assembly_fit_review_v1.md'):
        path = HERE / name
        release['files'][str(path)] = digest(path)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
