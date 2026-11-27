import copy
import json
from pathlib import Path

from common import HERE, SUP, digest, object_hash, read, save
from geometry_consistency_v1 import Controller as GeometryController
from geometry_consistency_v1 import POLICY as GEOMETRY_POLICY, policy_binding as geometry_binding
from geometry_preparation_v1 import POLICY as PREPARATION_POLICY, policy_binding as preparation_binding
from efficient_defaults_v1 import ENTRY_POLICY, efficiency_binding, initialize_efficient
from original_assembly_v1 import Backend as OriginalBackend, State, restore_original
from workflow_efficiency_v1 import EfficiencyMixin, POLICY as EFFICIENCY_POLICY
import evidence_dependencies_v1
import stage_work_package_v1


POLICY = 'stage_workflow_v1'
ENTRY_BINDING = dict(workflow_version='v1', controller='stage_workflow_v1.Controller')
INSTRUCTIONS = '''Stage workflow v1, retaining all four roles and existing geometry acceptance:
After joint candidates are accepted, try rigid assembly with the accepted original solid first. No identity repair, repair plan or region is required for this branch; repair remains absent, not automatically accepted. Read outputs/solid_repair_final/raw.npz and the frozen scale for preflight diagnostics; the controller creates a byte-identical outputs/stage_repair/repaired.npz alias only inside an assembly attempt for old tools. Original independent collision, contact, rigid-pose, export and final global checks remain mandatory. Assembly proposal code may only propose poses, never modify A/B.
If assembly fails, inspect the evidence and distinguish pose/interface uncertainty, upstream generation defects, and justified local editing. Failure is not proof that cutting or upstream regeneration is needed. To enter actual repair, escalate with current evidence; global can rollback to repair. All existing combined plan/region approvals, structure protection and repair comparisons then apply. Global may instead resume rigid search or route a supported upstream issue. Never fabricate a repair assessment on the original-source branch. The original-source assembly comparison retains the same fields and requires fit=unknown when no measured preferred version exists.
Bounded stage work packages use execute_stage:{stage:CURRENT,operation:"work_package",parameters:{steps:[{action:ACTION,arguments:OBJECT},...]}}. Two or three read-only steps may combine retrieve_methods/read_method/read_diagnostic/inspect_provenance with known arguments. Alternatively use exactly two steps: review_stage with a current token and an explicit assessment, then a read-only step or an already specified execute_stage with operation=default for the next owned stage. No new code, no precommitted retry, no execution followed by review of an unseen result, no global actions and no cross-role steps. Each original authorization and numeric check still runs. Stop on failed review, errors, handoff or pause; examine the returned per-step results rather than replaying a partially completed package. New geometry, failures or decisions still return to the specialist.
Trusted inspect_B results may be rebound when complete B, attachment type and frozen code are unchanged. This never opens B earlier, never transfers B evidence to MM/TRELLIS, never reuses A/B fit or generic agent diagnoses, and never counts as new experimental progress. Existing task cards and role memory remain the shared state; do not create another task system.'''


def policy_binding():
    paths = [HERE / name for name in ('state.py', 'runtime.py', 'backend.py', 'collaboration.py',
        'stage_worker.py', 'adapters.py', 'autonomous.py', 'joint_interfaces.py', 'interface_access.py')]
    paths += [SUP / 'checks.py', SUP / 'ball_socket_mm_v1/mating.py']
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS),
        original_contracts_sha256=object_hash({str(path): digest(path) for path in paths}))


class Backend(OriginalBackend):
    def diagnostic(self, role, code=None, kind='numeric', method=None, parameters=None, reuse_diagnostics=None, historical_attempts=None):
        original = super().diagnostic
        if kind != 'inspect_b' or any((code, method, parameters, reuse_diagnostics, historical_attempts)):
            return original(role, code, kind, method, parameters, reuse_diagnostics, historical_attempts)
        return evidence_dependencies_v1.inspect_b(self, role, lambda: original(role, kind=kind))


class WorkflowMixin:
    def snapshot(self, role):
        messages = super().snapshot(role)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen stage workflow policy changed')
        messages = copy.deepcopy(messages)
        body = json.loads(messages[1]['content'][0]['text'])
        body['stage_workflow'] = dict(version=POLICY, work_package_max_steps=3,
            package_requires_active_specialist=True, unseen_result_review_forbidden=True)
        if role in ('assembly', 'global'):
            body['stage_workflow'].update(original_first=self.state.original_route(),
                repair_requested=bool(self.state.data.get('repair_requested')), actual_repair_optional=True,
                original_assembly_preservation='Independent original input binding plus existing rigid/export checks; no performed repair claim')
        messages[0]['content'] += '\n' + INSTRUCTIONS
        messages[1]['content'][0]['text'] = json.dumps(body, ensure_ascii=False, allow_nan=False)
        return messages

    def execute(self, role, action, args):
        if action == 'execute_stage' and args.get('operation') == 'work_package':
            return stage_work_package_v1.execute(self, role, args, super().execute)
        if action == 'restore_version':
            record = next((row for row in self.state.data.get('versions', []) if row['id'] == args.get('version_id')), {})
            if record.get('geometry_source'):
                return restore_original(self, role, args)
        return super().execute(role, action, args)


class Controller(EfficiencyMixin, WorkflowMixin, GeometryController):
    def __init__(self, directory):
        super().__init__(directory)
        expected = {ENTRY_POLICY: ENTRY_BINDING, POLICY: policy_binding(), GEOMETRY_POLICY: geometry_binding(),
            EFFICIENCY_POLICY: efficiency_binding(), PREPARATION_POLICY: preparation_binding()}
        if any(self.state.spec.get(key) != value for key, value in expected.items()) or not self.state.spec.get('v1_collaboration'):
            raise ValueError('Use stage_workflow_v1 only for explicitly bound new v1 runs; do not upgrade historical runs')
        self.state = State(Path(directory))
        self.backend = Backend(self.state)


def initialize_workflow(initializer, *args, **kwargs):
    def initialize_base():
        directory = Path(initializer(*args, **kwargs))
        state = State(directory)
        if not state.spec.get('v1_collaboration') or POLICY in state.spec:
            raise ValueError('Initialization-only: a fresh collaboration-enabled v1 run is required')
        return directory

    directory = initialize_efficient(initialize_base)
    state = State(directory)
    state.spec.update({ENTRY_POLICY: dict(ENTRY_BINDING), POLICY: policy_binding()})
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for name in ('stage_workflow_v1.py', 'original_assembly_v1.py', 'original_assembly_worker_v1.py',
            'stage_work_package_v1.py', 'evidence_dependencies_v1.py', 'run_stage_workflow_v1.py',
            'ops/launch_stage_workflow_v1.py', 'protocols/stage_workflow_v1.md'):
        path = HERE / name
        release['files'][str(path)] = digest(path)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
