import copy
import json
from pathlib import Path

import section_fit_guard_v1 as guard
import stage_workflow_v1 as workflow
from common import HERE, digest, object_hash, read, save
from geometry_consistency_v1 import Controller as GeometryController


POLICY = 'section_fit_trial_v1'
ENTRY_BINDING = dict(workflow_version='v1', controller='section_fit_trial_v1.Controller')
UPSTREAM = ('mm', 'trellis', 'cleanup', 'scale', 'solid')
INSTRUCTIONS = '''User-authorized isolated v1 section-fit trial. Reuse existing MM/TRELLIS/cleanup/scale/solid bytes, no GPU or regeneration and no hidden GT. Historical failures and unresolved shape evidence remain valid; do not claim full restoration merely from fit. The prior A-only depth-investigation directive is superseded by this bounded downstream trial, not erased. Invalidated upstream attempts are NOT accepted: TRELLIS must explicitly execute operation=import for trellis, cleanup, scale and solid, review each fresh independent receipt, then obtain the normal global handoff. These imports are exact frozen upstream bytes, no new geometry or scale. MM remains accepted. If the checkpoint is fundamentally unsuitable, report that rather than fabricate approval.
Assembly may use complete B after the normal handoff. The generated hole is an estimate, not design truth. Measure the current A channel and true B interface; jointly choose supported candidates, transverse coordinate frame and target clearance. A prior rigid-only failure exists; do not replay identical poses. Global may rollback to repair after the new candidate review if evidence supports section calibration. No whole-body uniform scale and no default destructive bore cutting. The permitted trial is a monotone transverse coordinate map preserving every axial coordinate and mesh connectivity: channel-band coordinates stretch, exterior-wall coordinates translate with the matching wall. This changes the outer section too; review whether visible shape, supported material and the approved structural budgets permit it. It does not preserve every Euclidean wall thickness automatically. Do not claim otherwise. Original region, structure, collision, contact, export and final checks all still apply. Choose contact/distance constraints consistent with the declared clearance, not four zero-gap contacts if deliberately using positive clearance. No metric-only or zero-collision-only success.
The existing combined propose_region.proposal additionally requires section_fit_contract with EXACT fields: {method:"monotone_section_map_v1",origin_mm:[x,y,z],basis_rows:[[u_x,u_y,u_z],[v_x,v_y,v_z],[axis_x,axis_y,axis_z]],source_bounds_mm:[[u_low,v_low],[u_high,v_high]],target_bounds_mm:[[u_low,v_low],[u_high,v_high]],evidence_ids:[current IDs]}. Basis rows must be right-handed orthonormal. Bounds are in this local frame in mm, not world coordinates. Source bands, target bounds and their evidential interpretation are your proposal, not provided by the developer. Include their evidence in the region evidence_ids. Existing repair_plan.execution is your novel code writing native-unit /work/repaired.npz, and existing structure_contract remains mandatory. For each transverse coordinate q, source low/high l,h and target L,H: q<=l maps to q+L-l; q>=h maps to q+H-h; otherwise maps to L+(q-l)*(H-L)/(h-l). Leave axial q unchanged; transform back to native mesh coordinates. Preserve face indices. Normal floating-point roundoff is allowed. The trusted new checker verifies this approved map and axial/connectivity preservation; its tolerance max(1e-7 mm, original diagonal*1e-9) is ONLY mapping fidelity, not a change to contact/collision thresholds. The contract is frozen with global region approval. Do not edit B. Agent-chosen parameters, code, budgets, evidence and verdicts are required; the principal assistant supplies no case-specific geometry or pose. Failure is an allowed outcome.''' 


def policy_binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS),
        guard_sha256=digest(HERE / 'section_fit_guard_v1.py'))


class Backend(workflow.Backend):
    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        if stage in UPSTREAM and (stage == 'mm' or operation != 'import'):
            raise PermissionError('This trial freezes upstream geometry; only explicit CPU imports restore invalidated TRELLIS-owned stages')
        if stage == 'repair':
            region = next((row for row in reversed(self.state.data['regions'])
                if row['status'] == 'approved' and row['model_hash'] == self.model_hash()), None)
            if region is None:
                raise ValueError('Combined section mapping, plan and region approval required')
            guard.require_approval(region)
        return super().execute(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)

    def run_worker(self, root, settings, name='worker'):
        status = super().run_worker(root, settings, name)
        if name != 'worker' or settings.get('stage') != 'repair' or status != 0:
            return status
        receipt = read(root / 'inspection/receipt.json')
        try:
            result = guard.inspect_root(root, settings['region'])
        except Exception as error:
            result = dict(passed=False, reason=type(error).__name__ + ': ' + str(error))
            save(root / 'inspection/section_fit.json', result)
        receipt['checks']['approved_section_mapping'] = result['passed']
        receipt['hard_pass'] = bool(receipt['hard_pass'] and result['passed'])
        receipt.setdefault('evidence', {})['section_fit'] = result
        save(root / 'inspection/receipt.json', receipt)
        return status


class Controller(workflow.EfficiencyMixin, workflow.WorkflowMixin, GeometryController):
    def __init__(self, directory):
        super().__init__(directory)
        expected = {workflow.ENTRY_POLICY: ENTRY_BINDING, workflow.POLICY: workflow.policy_binding(),
            workflow.GEOMETRY_POLICY: workflow.geometry_binding(), workflow.EFFICIENCY_POLICY: workflow.efficiency_binding(),
            workflow.PREPARATION_POLICY: workflow.preparation_binding(), POLICY: policy_binding()}
        if (any(self.state.spec.get(key) != value for key, value in expected.items())
                or self.state.spec.get('generation_authorized') is not False or self.state.spec.get('gpu') is not None
                or not self.state.spec.get('v1_collaboration') or not self.state.spec.get('structure_protection_v1')):
            raise ValueError('Explicit frozen isolated v1 section-fit trial required')
        self.state = workflow.State(Path(directory))
        self.backend = Backend(self.state)

    def snapshot(self, role):
        print(json.dumps(dict(event='requesting_decision', role=role, stage=self.state.next_stage())), flush=True)
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + (INSTRUCTIONS if role in ('assembly', 'global') else INSTRUCTIONS.split('\nAssembly may')[0])
        return messages

    def execute(self, role, action, args):
        if action == 'execute_stage' and args.get('operation') == 'work_package':
            return workflow.stage_work_package_v1.execute(self, role, args, self.execute)
        if action == 'propose_region':
            proposal = args['proposal']
            contract = guard.validate(proposal.get(guard.FIELD))
            if 'approved_section_hash' in proposal or not set(contract['evidence_ids']).issubset(proposal.get('evidence_ids', [])):
                raise ValueError('Current evidence and unsigned section proposal required')
            if proposal.get('repair_plan', {}).get('execution', {}).get('operation') != 'novel':
                raise ValueError('Section fitting requires an explicit agent-authored map program')
        stamp = None
        if action == 'review_region' and args.get('accepted'):
            region = next(row for row in reversed(self.state.data['regions']) if row['region_id'] == args['region_id'])
            stamp = guard.approval_hash(region)
        result = super().execute(role, action, args)
        if stamp is not None:
            region['approved_section_hash'] = stamp
            self.state.commit()
        print(json.dumps(dict(event='action_finished', role=role, action=action,
            status=result.get('status', result.get('region_status')), attempt=result.get('attempt'),
            hard_pass=result.get('hard_pass')), ensure_ascii=False), flush=True)
        return result
