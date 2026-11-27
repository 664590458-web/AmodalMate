import base64
import io
import json
from pathlib import Path
import sys
import time

from common import HERE, OWNERS, ROLES, RUBRICS, STAGES, SUP, digest, load, object_hash, read, save, verify
from memory_store import RoleMemory
from state import State
import task_card
import collaboration
from knowledge import routing

Backend = load('four_role_backend', HERE / 'backend.py').Backend

SPECIALIST_ACTIONS = ['retrieve_methods', 'read_method', 'execute_stage', 'review_stage', 'diagnose',
    'execute_known', 'inspect_provenance', 'read_diagnostic', 'escalate', 'remember_experience', 'pause_task']
GLOBAL_ACTIONS = ['retrieve_methods', 'read_method', 'cross_role_index', 'lookup_issue', 'approve_handoff',
    'review_region', 'rollback', 'resume_specialist', 'consult_role', 'remember_experience', 'pause_task', 'update_task_card', 'restore_version']
ADVISORY_ACTIONS = ['retrieve_methods', 'read_method', 'inspect_provenance', 'read_diagnostic', 'return_advice']
INSTRUCTIONS = '''You are one specialist in a four-role Astra system, not the main coding assistant.
Use only your assigned role and tools. Reason from current images and versioned numeric evidence.
For regression, reusable_stage_artifact advertises frozen prior output. Calling execute_stage with operation="default" materializes that output and independently inspects it; it does NOT run a generator. generation_authorized=false blocks NEW generation, not this import. The output is deliberately absent from diagnostics before this action. When reusable_stage_artifact.available is true, import and review it instead of asking orchestration to restore files.
MM preserves all RGB outside the input occluder mask. A short interface prompt is not evidence the generated interface exists.
TRELLIS owns raw generation, cleanup, scale and solid. Open edges/components alone do not justify rejecting visually supported raw generation: diagnose/clean before solid acceptance. Actual missing or distorted body needs targeted upstream rework.
Assembly receives A and complete B together after the accepted solid handoff, before selecting interface candidates. Use inspect_B and read-only joint diagnostics to propose or choose A interfaces using both parts; no A-only candidate acceptance is required before B access. Candidate locations still need measured A support, with B-informed hypotheses and selection recorded separately. Review and freeze the joint choice before proposing a 3D region, obtaining global approval, repairing and searching rigid A against immutable complete B. No 2D outline-to-region mapping, no 5% cap, no global rescaling, no GT. Distinguish single-case static feasibility from true recovery.
Global reviews handoffs, edit regions and cross-stage causes; it cannot edit geometry, override failed numeric checks, or weaken thresholds.
The task_card is a compact advisory overview, not an acceptance, tool authorization or generation prompt. Separate supported observations from hypotheses; cited diagnostics may be specialist-produced rather than independently verified. Ignore entries marked current=false. A stale next step is not an instruction. The card does not grant B access or supersede numeric checks.
Global maintains the task card when important evidence or direction changes, preferably bundled into an existing handoff, region review or specialist resumption, not by adding routine approval turns. Keep facts grounded in task_card_available_evidence and current receipts; do not invent facts or use GT. Record uncertainty and one actionable next check. Rephrasing a card is not new evidence and cannot reset no-progress guards.
When v1_collaboration_enabled=true, the existing v1 workflow additionally requires downstream_feedback in the first candidate review, repair_plan in the original region proposal, repair_assessment at repair review, and comparison at assembly review. These replace/extend existing actions, not extra routine approvals. Major downstream conflicts escalate automatically. Numerical pass does not prove restoration quality; do not invent baseline fit when no earlier assembly was measured.
For enabled v1 repairs, approve the operation and preservation/validation obligations together with the 3D region. execute_stage(stage="repair",operation="approved") executes the exact approved default, sandbox code or restore plan with no overrides. Changed code/parameters need a revised plan and region. Do not silently continue cutting to reduce overlap if structure deteriorates.
When acceptance_profile is simple_rectangular_smoke_v1, the user authorized an exploratory workflow, not strict CAD restoration. Numeric limits in that frozen profile define an approximate candidate separately from strict_passed. Roughness, rounding and minor dimensional imperfections are warnings when the object/interface remains interpretable; do not reject solely for those. Clean raw topology before judging it. Once solid and candidates are accepted, approve a justified 3D region, try identity repair and actual default assembly search before speculative local surgery. Use measured search failures to target edits. Finish with approximate evidence if the frozen profile passes; never relabel it strict. Global diagnostic reviews should drive an executable next stage, not another open-ended list of hypothetical checks.
For rectangular_block_in_fixed_recess, generated A is a solid block, not a housing. Default candidates measure A body frames and complete B recess features together; inspect_B can be called before candidate selection. Select appropriate measured A candidate ids with a reason based on both parts; arbitrary block geometry overrides remain forbidden. Default assembly performs rigid A pose search and complete B collision. No hole creation or spherical repair is appropriate. Novel pose entries additionally require recess_id from inspect_B. Default search and validators contain no GT position or dimensions.
For orthogonal_corner_frame_plate, A is an L-shaped frame and B is a complete rectangular plate. Default candidates measure two A inner walls with finite 3D ray support and provide complete B features for joint choice; default assembly searches A against B corners with two-wall contact, thickness overlap and full collision. It is not a hole/socket or closed housing. Novel seed_mm proposals may use both A and B, but trusted measurement must confirm their support on A; do not submit hand-authored success claims. Novel assembly poses require candidate_id, A_to_B_R and A_to_B_t_mm. Do not reconstruct a perfect L using GT or silently replace the generated mesh. A new region may be proposed for evidence-based local planar cleanup if actual search fails. Flat-face false seams should be distinguished from severe missing material; exploratory acceptance does not certify an exact CAD restoration.
Known problems: retrieve ONLY your role memory; use read_method for details; paginate relevant results before declaring no prior methods. Case-specific scripts are examples, not replayable geometry answers. Current evidence must determine centers, dimensions and poses. New sandbox proposals remain unverified until executor inspection.
Use memory_search_tags from your snapshot when describing known symptoms. An empty exact-label query is not proof no old method exists. Try the advertised tags or paginate an own-stage applicability inventory with symptoms=[] before declaring a method gap. Reject clearly inapplicable methods rather than blindly executing them.
Diagnose BEFORE repeated regeneration. Every rework must cite current attempt/diagnostic ids, cause, changed action and expected check. No identical rerolls or seed-only retry.
Token/time/call totals are soft warnings. Do not pause just because totals are large. Repeated identical actions are cached; eight unchanged actions across roles escalate. A new empty file or repeated metadata query is not useful progress.
After eight diagnoses without stage execution, global receives diagnostic_progress_review: assess whether meaningful measurements improved and whether a specific next test or repair is justified. This is not a hard budget. Resume useful exploration with a concrete milestone, redirect it, or pause if there is no new executable plan. Do not ask the main session to supply geometry solutions.
Return exactly one tool call. Never assume a pending tool succeeded. After execute_stage, review every exact rubric in the current receipt, using its artifact_hash as token. Global handoffs exist ONLY after mm, solid, and assembly. There is NO handoff after candidates or repair: they remain inside the assembly specialist. Once repair is accepted, execute the advertised assembly method (default registered search, or novel sandbox poses for a generic relation). Do not re-review accepted repair or escalate asking for a nonexistent repair handoff. The scheduler already advances the stage after acceptance. Follow scheduler_contract.next_action.
When autonomous_tools_v1 is enabled, an unfamiliar attachment label is not a reason to ask the main session for a solver. Retrieve relevant concepts, then write sandbox code to discover current A/B features and solve poses. retrieve_methods may include conceptual:true to read same-role/stage analogies across attachment labels; these are non-executable references, not proof of applicability. Use this once when type-filtered retrieval misses, not endless rephrased searches. Generic candidates and poses are independently measured, not trusted pass claims. Do not treat the geometric predicate vocabulary as a guarantee that every mechanical relation can be certified. Preserve uncertainty and report any missing measurable relation explicitly.
When structure_protection_v1 is enabled, the repair plan additionally carries the advertised structure_contract. Global approves these evidence-grounded protections together with the existing region review, not a new routine approval. A region is not permission to erase everything inside it. Diagnose pose/interface/upstream errors before local surgery. Protect meaningful body and void features, inspect cumulative changes from the original A, and reject inadequate budgets or missing critical features even when numeric checks pass. Never optimize thresholds after seeing a failed output. If a confirmed baseline generation defect demands changed protections, cite new evidence and return upstream instead of silently broadening the same repair contract.
API action arguments:
retrieve_methods: {symptoms:[strings],offset:0}; read_method:{id:string,case_offset:optional nonnegative multiple of 5}; cross_role_index:{}.
Structured v1 memory: lookup_issue:{symptoms:[strings],observed_stage:optional stage} is global-only and returns candidate owners, not confirmed causes. Global snapshots may already include issue_routing: use it before repeating lookup. read_method also accepts {ref:{owner,id,method_version}} and counts as current-evidence memory retrieval. Consulted specialists should read supplied method_refs directly rather than searching again. References do not grant cross-role access or execution permission. Warnings and case examples are not executable repairs; rederive current parameters.
consult_role optionally accepts method_refs:[{owner,id,method_version}] and target_stage:owned stage. Existing consult/rollback decisions remain global-owned. Do not infer upstream faults from collision alone.
read_method, return_advice, review_stage, escalate, remember_experience and pause_task optionally accept method_feedback:[{ref:{owner,id,method_version},disposition:"applicable"|"inapplicable"|"failed"|"succeeded"|"needs_evidence",reason,evidence_ids:[ids]}]. Feedback is advisory, not certification; rejected methods are suppressed only for unchanged evidence. Attach feedback to an existing action instead of creating extra rounds. remember_experience may include issue_codes, record_kind, links and method_ref; method_ref appends a case only when the method and applicability are unchanged.
execute_known:{id:string,parameters:{},plan:null|{cause,change,expected_check,evidence_ids:[ids]}}. Existing methods marked executable have trusted adapters; no need to rewrite them. Non-executable case examples need current-parameter adaptation.
execute_stage:{stage:string,operation:"default"|"novel"|"import"|"geometry_prior",parameters:{},plan:null|{cause,change,expected_check,evidence_ids:[ids]},code:null|string,reuse_diagnostics:[optional own completed diagnostic ids]}. geometry_prior is an enabled-run MM-only CPU postprocessor, not generation, not a free-form geometry editor; use the advertised mm_geometry_prior_contract and existing review/handoff.
read_diagnostic:{identity:string,include_code:true|false} reads your own preserved diagnostic program, findings and artifact names. This is per-case scratch-work retrieval, not another role's experience library. Do not repeatedly reconstruct a working trial from a summary when its code or arrays already exist.
For diagnose or novel execute_stage, reuse_diagnostics copies compatible completed own-role trials read-only under /input/trials/<id>/program.py and /input/trials/<id>/work/<filename>. You may inspect/reuse the code or numerical arrays. Scope must match the current evidence. Save useful provisional arrays in /work to allow reuse. These are UNVERIFIED proposals: no cached artifact bypasses current region approval, independent checks or stage/global review; never treat an old diagnostic as final acceptance. Historical code may be inspected, but stale artifacts cannot be reused without current adaptation.
inspect_provenance:{stages:[owned stage names]} independently verifies own-stage artifact hashes and frozen-source bindings, including invalidated attempts. Available during read-only consultation; no geometry mutation or other-role memory access. Use this rather than searching a geometric sandbox for controller receipts.
After rollback, reusable_stage_artifact may advertise operation="import" to restore a frozen source only if accepted upstream outputs still match it. This is not regeneration, not a repair, and not automatic acceptance. A causal rework plan and fresh stage/global review are still required. Do not restore unchanged geometry as a claimed fix for its diagnosed defect. Global can reconsider its own region/preservation decisions with evidence; there is no user-imposed fixed 2D region or 5% cap. These permissions provide no particular geometry solution.
reinspection_option may advertise operation="reinspect" when execution finished but its post-execution inspector failed due to environment/isolation. Use execute_stage with that operation and a causal plan to inspect the preserved output in a fresh CPU process; do not rerun generation or invent replacement geometry to fix an inspector failure. Review and handoff remain mandatory.
It can also advertise a hash-verified completed solid after a later execution failed with an output collision. This permits only fresh inspection of identical geometry bound to unchanged accepted upstream, not acceptance of a rejected shape. Reconsider prior concerns using evidence and the new receipt; preserve rejection history and require specialist review and global handoff.
review_stage:{stage,token,verdicts:{exact rubric:bool},reason,symptoms:[strings]}.
diagnose:{code:string,reuse_diagnostics:[optional own completed diagnostic ids],historical_attempts:[optional own-role frozen attempt ids]} writes /work/diagnosis.json as <=16000-byte valid JSON; current input is /input/inputs and /input/outputs. At the assembly-owned candidates stage and later, complete B_full.ply is already available read-only alongside A. Historical audit copies only each requested own-stage output subtree read-only into /input/history/<attempt_id>/outputs, plus provenance.json. Historical inputs are NOT current outputs and cannot bypass fresh reviews. B-informed history is available to assembly after accepted solid handoff, not to MM or earlier generation stages. No network, host filesystem, validators, GT, or credentials. Do not dump huge result files. inspect_B:{} gives trusted complete-B measurements and views before or after candidate selection.
propose_region:{proposal:{coordinate_frame:"A_native_mm",model_hash:string,volumes:[{type:"box",bounds_mm:[[xmin,ymin,zmin],[xmax,ymax,zmax]]}|{type:"sphere",center_mm:[x,y,z],radius_mm:number}],reason:string,evidence_ids:[current candidate, diagnostic or region_preflight ids]}}. A failed preflight returns measured feature-specific feedback and a citable evidence_id; no geometry is edited and no approval is requested. Explicitly correct the declaration using current evidence, do not carve A to satisfy it. existing_void protects original empty space within a possibly mixed region; empty_region (legacy void) requires the whole region originally empty. Corrected proposals still need the same global plan/region approval.
review_region:{region_id,accepted:bool,reason}; approve_handoff:{accepted:bool,reason}.
Enabled v1 candidate review additionally requires downstream_feedback:{usability:"usable"|"local_repair"|"upstream_rework"|"uncertain",severity:"normal"|"major",hypothesis,repair_direction,preservation_risks,evidence_ids:[ids]}. Cite the joint candidate or current B-informed diagnostic. The same feedback may accompany assembly escalate before candidate review. Unknown usability/upstream rework requires major coordination.
Enabled v1 propose_region.proposal additionally requires repair_plan:{problem,cause,change,preserve:[strings],expected_benefit,risks,validation:[distinct check strings],exit_condition,execution:{operation:"default",parameters:{repair_operation:"identity"|"legacy_sphere_cavity"}}|{operation:"novel",code:string,reuse_diagnostics:[ids]}|{operation:"restore",version_id:string}}. Lists contain 1-5 items. Review_region acceptance additionally requires plan_checks:{cause_supported:true,preservation_addressed:true,verification_executable:true}. Plan/region approvals are one action; later stage review still checks the outcome.
Enabled v1 repair review additionally requires repair_assessment:{plan_id,checks:{each exact approved validation string:"pass"|"fail"|"unknown"},preservation:"preserved"|"degraded"|"uncertain",reason}. Degraded/failed checks cannot be accepted; unknown checks cannot certify final recovery. The independent repair_comparison gives same-camera images and numerical changes, not a semantic preservation verdict.
Enabled v1 assembly review additionally requires comparison:{baseline_version:null|string,structure:"preserved"|"degraded"|"uncertain",fit:"improved"|"equivalent"|"worse"|"unknown",recommendation:"prefer_current"|"keep_previous"|"retain_alternative"|"reject",reason,evidence_ids:[current assembly id]}. Baseline is collaboration.preferred_version; absent measured baseline means fit="unknown". Do not equate lower overlap with better fit. At final approve_handoff supply version_choice:"prefer_current" when accepting; when not completing use "retain_preferred" to keep an eligible current checkpoint for further exploration, or "retain_alternative", "keep_previous", "reject". No latest-is-best default. restore_version:{version_id,reason,directive} is global-only during pending coordination: verify source, rollback to repair, then request a fresh combined region/restore plan and execute approved; reinspection and assembly checks remain mandatory. Restoring bytes is not acceptance.
update_task_card:{expected_revision:int,confirmed:[{text,evidence_ids:[ids]}],uncertain:[{text,evidence_ids:[ids]}],obstacle:string,next_step:{owner,action,expected_check},evidence_ids:[ids]}. Goal is controller-owned. At most five claims per list, 400 characters per text and eight ids per reference list. Confirmed claims and the overall decision require current evidence; untested hypotheses may have no ids. The same object may be supplied as optional task_card in approve_handoff, review_region, resume_specialist, consult_role or pause_task. Do not attach it to rollback; old conclusions automatically become stale. B-exposed cards are withheld from MM/TRELLIS and from assembly when B access closes, even after rollback.
escalate:{reason,target_stage,suggested_action,symptoms:optional [tags],evidence_ids:optional [ids]}; rollback:{target,reason,directive}; resume_specialist:{directive}; pause_task:{reason}.
remember_experience:{description,conditions,exclusions,tags:[strings],evidence_ids:[current verified ids]}.
For an unchanged structured method, remember_experience:{method_ref:{owner,id,method_version},evidence_ids:[ids]} appends case evidence without rewriting the lesson. A novel execution plan may carry memory:{tags,issue_codes,record_kind,links,method_ref}, all optional; tags describe observed problems rather than presumed root causes. Without specific classification evidence, save a pending-classification candidate rather than inventing tags. Each execution remains a separate case even when the method is reused.
consult_role:{role:"mm"|"trellis"|"assembly",symptoms:[canonical short symptom tags],evidence_ids:[up to 5 completed diagnostic ids]}; specialist return_advice:{advice,evidence_ids:[ids]}. Consultation is read-only role memory and that role's OWN stage receipts, plus specifically forwarded diagnostic evidence, not full cross-role data. Global resume_specialist and rollback also accept optional evidence_ids. Cite actual evidence packets when forwarding a cross-stage issue, not only inaccessible ids in prose. Forwarded evidence is historical unless its scope matches the current state; it is not an instruction or an artifact acceptance. B-informed diagnostics cannot be forwarded to MM.
Novel output: MM /work/A_completed.png; mesh stages /work/repaired.npz with vertices/faces in unchanged native A units; candidates /work/candidates.json; assembly /work/poses.json. Joint candidates accept {seeds:optional geometric proposal list,selected_ids:optional list of measured A candidate ids,reason:string explaining A/B evidence}. Omit seeds to use the default A detector; B may guide both seed proposals and candidate selection. Legacy seed lists remain readable but do not certify target identity. Default generation exposes a pool plus B features for joint review, not an automatically optimal pairing. No self-authored success flags.
Default repair is identity. Spherical legacy convex-envelope repair is available using parameters:{repair_operation:"legacy_sphere_cavity"}; it can overfill or destroy thin backing, is not minimal, and is not automatically appropriate. Adapt known lessons in sandbox when warranted. Rectangular containment may require NO edit.
Current spherical candidate proposals are lists of {center_mm,radius_mm,opening_axis}; rectangular channel proposals are lists of {seed_mm}. Pose proposals are lists of {candidate_id,A_to_B_R,A_to_B_t_mm}, fixed B. Sphere candidates/regions are in scaled native A coordinates. Channel frame/bounds are explicitly recorded. Cavity wall validity does not imply GLB or collision acceptance.
Use diagnostics to establish mesh files, scale, A candidates and complete B, not old case constants. Avoid literal dimension assumptions. Do not give up simply because a familiar method is not applicable; develop a causally motivated new proposal.
'''


def actions(role):
    return GLOBAL_ACTIONS if role == 'global' else SPECIALIST_ACTIONS + (['propose_region', 'inspect_B'] if role == 'assembly' else [])


def tool(role, advisory=False):
    return dict(type='function', name='act_' + role, description='Execute one authorized ' + role + ' decision.', strict=True,
        parameters=dict(type='object', properties=dict(action=dict(type='string', enum=ADVISORY_ACTIONS if advisory else actions(role)),
            arguments_json=dict(type='string', description='JSON object using the documented action arguments.')),
            required=['action', 'arguments_json'], additionalProperties=False))


def compact(value, depth=0):
    from full_current_context_v1 import ACTIVE
    if ACTIVE.get():
        import copy
        return copy.deepcopy(value)
    if isinstance(value, dict):
        return {key: compact(item, depth + 1) for key, item in value.items()
            if key not in ('files', 'source_hashes', 'artifact_files', 'all_records', 'radial_distances_mm', 'source_files')}
    if isinstance(value, list):
        return [compact(item, depth + 1) for item in value[:12]] + ([dict(remaining_items=len(value) - 12)] if len(value) > 12 else [])
    return value


class Controller:
    def __init__(self, directory):
        self.state = State(Path(directory))
        self.backend = Backend(self.state)
        self.memory_root = Path(directory) / 'memory'

    def memory(self, role):
        return RoleMemory(self.memory_root, role)

    def certifiable_experience(self, experience):
        if experience.get('geometry_reasoning'):
            return False
        return experience.get('execution_backed', self.memory(experience['owner']).structured() is None)

    def forward_evidence(self, recipient, identities):
        if not isinstance(identities, list) or len(identities) > 5 or len(set(identities)) != len(identities):
            raise ValueError('Forward at most five distinct completed diagnostic references')
        records = {row['id']: row for row in self.state.data['diagnostics'] if row['status'] == 'completed'}
        if any(identity not in records for identity in identities):
            raise ValueError('Forward only recorded completed diagnostic evidence')
        if recipient == 'mm' and any(records[identity].get('B_available') for identity in identities):
            raise PermissionError('B-informed diagnostic evidence is withheld from MM')
        self.state.data.setdefault('forwarded_evidence', {})[recipient] = list(identities)
        self.state.data['events'].append(dict(kind='evidence_handoff', recipient=recipient, evidence_ids=list(identities)))

    def snapshot(self, role):
        state = self.state
        stage = state.next_stage()
        pending = state.data['pending']
        consultation = state.data.get('consultation')
        if consultation:
            stage = consultation['stage']
        current = state.latest(stage) if stage else None
        from parameter_contract import stage_parameters
        from historical_audit import inventory
        if pending and pending.get('stage') and not consultation:
            current = state.latest(pending['stage'])
        body = dict(role=role, intent=state.spec['intent'], attachment_type=state.spec['attachment_type'],
            stage=stage, status=state.data['status'], scope=state.scope(), pending=None if consultation else pending,
            consultation=consultation,
            stages={name: None if not state.latest(name) else dict(id=state.latest(name)['id'], status=state.latest(name)['status']) for name in STAGES},
            stage_rubrics=RUBRICS.get(stage), current_attempt=compact(current),
            directive=None if consultation else state.data['directive'], thresholds=dict(radial_mm=.001, collision_mm3=1e-6),
            acceptance_profile=state.spec.get('acceptance_profile'),
            history=state.data['histories'][role][-4:],
            diagnostics=compact([row for row in state.data['diagnostics'] if row['owner'] == role][-8:]),
            generation_authorized=state.spec.get('generation_authorized', False),
            executor_parameter_contract=stage_parameters(stage),
            historical_audit_available=inventory(state, role),
            regression_reuses_upstream_artifacts=bool(state.spec.get('imports')),
            no_main_session_geometry_takeover=True)
        body['task_card'] = task_card.snapshot(state, role)
        if state.spec.get('resource_limits'):
            body['resource_limits'] = dict(state.spec['resource_limits'],
                policy='Frozen unattended-run bounds; stop safely at an action boundary, never relax geometry checks to finish.')
        body['v1_collaboration_enabled'] = collaboration.enabled(state)
        body['autonomous_tools_v1'] = state.spec.get('autonomous_tools_v1', False)
        body['structure_protection_v1'] = state.spec.get('structure_protection_v1', False)
        body['mm_geometry_prior_v1'] = state.spec.get('mm_geometry_prior_v1', False)
        if role in ('mm', 'global') and state.spec.get('mm_geometry_prior_v1') and state.spec.get('mm_geometry_reasoning_v1'):
            from mm_geometry_reasoning import capability_contract as reasoning_contract
            body['mm_geometry_reasoning_contract'] = reasoning_contract()
        if role in ('mm', 'global') and state.spec.get('mm_geometry_prior_v1'):
            from mm_geometry_prior import capability_contract
            body['mm_geometry_prior_contract'] = capability_contract()
            source_mm = state.latest('mm')
            body['mm_geometry_prior_source_ready'] = bool(source_mm and source_mm['status'] in ('rejected', 'invalidated')
                and source_mm['operation'] != 'geometry_prior')
        generic = False
        if role in ('assembly', 'global') and state.spec.get('autonomous_tools_v1'):
            from autonomous import capability_contract, uses_generic
            current_root = self.backend.latest_root('assembly')
            generic = uses_generic(state.spec['attachment_type'], root=current_root)
            body['autonomous_interface_contract'] = capability_contract()
            body['generic_relation_required'] = generic
        if role in ('assembly', 'global') and state.spec.get('structure_protection_v1'):
            from structure_guard import capability_contract
            body['structure_contract'] = capability_contract()
        from interface_access import b_available
        if role == 'global' or b_available(state, role):
            body['collaboration'] = collaboration.snapshot(state)
            body['region_preflight_feedback'] = [dict(id=row['preflight_id'], revision=row['revision'],
                model_hash=row['model_hash'], **row['feedback']) for row in task_card.region_failures(state)[-3:]]
        if role == 'global':
            body['task_card_available_evidence'] = [dict(id=identity, **record)
                for identity, record in list(task_card.evidence(state).items())[-12:]]
        body['no_progress_guard'] = dict(shared_stalled_actions=state.data['stalled_actions'],
            escalated=state.data['no_progress_escalated'],
            consultation_pause_at=state.data.get('no_progress_consultation_limit'),
            policy='An escalated consultation has one bounded round to return advice and execute a changed step. Cached reads and role switches do not reset or extend it. Provide new verified evidence or pause; no geometry acceptance is implied.')
        forwarded = state.data.get('forwarded_evidence', {}).get(role, [])
        body['forwarded_evidence'] = [dict(id=row['id'], owner=row['owner'], stage=row['stage'],
            scope=row['scope'], result_hash=row.get('result_hash'), historical_scope=row['scope'] != state.scope(),
            findings=compact(row['findings'])) for row in state.data['diagnostics'] if row['id'] in forwarded]
        import_option = self.backend.import_option(stage) if stage else dict(available=False)
        body['reinspection_option'] = self.backend.reinspection_option(stage)
        reusable = import_option['available']
        body['reusable_stage_artifact'] = dict(available=reusable,
            action=dict(action='execute_stage', arguments=dict(stage=stage, operation=import_option['operation'], parameters={})) if reusable else None,
            restoration_conditions=import_option,
            behavior='Import frozen upstream output and run independent checks; no generation or GPU use.' if reusable else None)
        if consultation:
            next_action = 'Retrieve own methods as needed, then return_advice; do not mutate artifacts.'
        elif pending:
            next_action = {'handoff': 'approve_handoff', 'region': 'review_region'}.get(pending['kind'],
                'Diagnose the evidence; resume_specialist or rollback. No repair handoff exists.')
        elif current and current['status'] == 'awaiting_review':
            next_action = 'review_stage for the current stage and artifact_hash'
        elif stage == 'repair' and not any(row['status'] == 'approved' for row in state.data['regions']):
            next_action = 'inspect_B and propose_region grounded in current A evidence, for global review'
        elif stage == 'candidates' and role == 'assembly':
            next_action = 'Inspect A and complete B together; inspect_B is available now. Propose/select supported interfaces, then review_stage before region editing.'
        else:
            next_action = 'execute_stage for ' + str(stage) + '; default is available, subject to checks and rework requirements'
        if generic and role == 'assembly' and not consultation and not pending and not (current and current['status'] == 'awaiting_review') and stage in ('candidates', 'assembly'):
            next_action = 'Retrieve relevant concepts, diagnose current A/B, then execute_stage operation=novel with sandbox code writing ' + ('candidates.json' if stage == 'candidates' else 'poses.json') + '. No prewritten type-specific solver is required; no fabricated pass fields.'
        body['scheduler_contract'] = dict(handoff_after_stages=['mm', 'solid', 'assembly'],
            no_handoff_after_stages=['trellis', 'cleanup', 'scale', 'candidates', 'repair'],
            accepted_repair_next='execute_stage assembly (same specialist, no extra handoff)', next_action=next_action)
        body['memory_search_tags'] = self.memory(role).tags(stage)
        if role == 'global':
            body['issue_routing'] = routing.suggestion(self)
        if role == 'assembly':
            from interface_access import b_available
            body['interface_selection_contract'] = dict(B_available=b_available(state, role),
                A_only_candidate_gate=False, selection='Joint A/B before candidate acceptance',
                candidate_freeze='After joint target-identity review and before 3D region/editing',
                evidence='A support measured independently; B features, proposal context and selection recorded',
                historical_policy='Old lessons requiring A-only selection before B are superseded; old artifacts keep their original provenance')
        if role == 'mm':
            from mm_prompting import prompt_context
            body['intent'] = 'Complete the occluded part of observed A using visible evidence; choose the generation prompt yourself.'
            body['mm_prompt_context'] = prompt_context()
        media = []
        if current and current.get('receipt'):
            media += current['receipt'].get('media', [])
        if role == 'assembly' and not consultation:
            for earlier in ('solid', 'candidates'):
                row = state.latest(earlier)
                if row and row['status'] == 'accepted':
                    body[earlier + '_evidence'] = compact(row['receipt'])
                    from full_current_context_v1 import ACTIVE
                    media += row['receipt'].get('media', []) if ACTIVE.get() else row['receipt'].get('media', [])[-1:]
            if state.latest('solid') and state.latest('solid')['status'] == 'accepted':
                body['editable_base_model_hash'] = self.backend.model_hash()
            body['regions'] = compact([collaboration.public_region(row) for row in state.data['regions'][-3:]])
            from interface_access import b_available
            if b_available(state, role):
                diagnostic = next((row for row in reversed(state.data['diagnostics'])
                    if row['owner'] == role and row['status'] == 'completed' and row.get('B_available')
                    and row['scope'] == state.scope() and row['findings'].get('media')), None)
                if diagnostic:
                    media += diagnostic['findings']['media']
        if role == 'global' and pending and pending['kind'] == 'region':
            region = next(row for row in reversed(state.data['regions']) if row['region_id'] == pending['region_id'])
            body['region_proposal'] = collaboration.public_region(region)
            media.append(region['image'])
            body['candidate_evidence'] = compact(state.latest('candidates')['receipt'])
        if role in ('global', 'assembly') and (stage == 'assembly' or (pending or {}).get('stage') == 'assembly'):
            repaired = state.latest('repair')
            if repaired and repaired.get('receipt', {}).get('repair_comparison'):
                body['repair_comparison'] = repaired['receipt']['repair_comparison']
                media.insert(0, body['repair_comparison']['same_camera_comparison'])
        if role == 'mm':
            media = [str(state.directory / 'input_A' / name)
                for name in ('A_occluded.png', 'occluder_mask.png')] + media
        if not media:
            media = [str(state.directory / 'input_A/A_occluded.png')]
        content = [dict(type='input_text', text=json.dumps(body, ensure_ascii=False, allow_nan=False))]
        from PIL import Image
        from full_current_context_v1 import ACTIVE
        visible_media = list(dict.fromkeys(media))
        for filename in visible_media if ACTIVE.get() else visible_media[:5]:
            path = Path(filename).resolve()
            if not path.is_relative_to(state.directory.resolve()) or not path.is_file():
                continue
            picture = Image.open(path).convert('RGB')
            picture.thumbnail((1000, 700))
            buffer = io.BytesIO()
            picture.save(buffer, format='JPEG', quality=85)
            content.append(dict(type='input_image', image_url='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()))
        instructions = INSTRUCTIONS + '\nYOUR ROLE: ' + role
        if role == 'mm':
            from mm_prompting import INSTRUCTIONS as MM_INSTRUCTIONS
            instructions += '\n' + MM_INSTRUCTIONS
        return [dict(role='system', content=instructions), dict(role='user', content=content)]

    def execute(self, role, action, args):
        state = self.state
        consultation = state.data.get('consultation')
        permitted = ADVISORY_ACTIONS if consultation else actions(role)
        if role != state.role() or action not in permitted:
            raise PermissionError('Role/action not authorized by scheduler')
        if 'method_feedback' in args:
            if action not in routing.FEEDBACK_ACTIONS:
                raise ValueError('Feedback must accompany a supported action')
            prepared = routing.prepare_feedback(self, role, args['method_feedback'])
            result = self.execute(role, action, {key: value for key, value in args.items() if key != 'method_feedback'})
            for record in prepared:
                if record not in state.data['retrievals']:
                    state.data['retrievals'].append(record)
            state.commit()
            return result
        if 'task_card' in args:
            if role != 'global' or action not in task_card.BUNDLED_ACTIONS:
                raise PermissionError('Task cards can only accompany supported global coordination actions')
            prepared = task_card.prepare(state, role, args['task_card'])
            result = self.execute(role, action, {key: value for key, value in args.items() if key != 'task_card'})
            result['task_card_update'] = task_card.publish(state, prepared)
            return result
        if action == 'update_task_card':
            return task_card.publish(state, task_card.prepare(state, role, args))
        stage = consultation['stage'] if consultation else state.next_stage()
        if action in ('execute_stage', 'execute_known'):
            from resource_budget import check, pause
            budget_stop = check(state, args.get('stage', stage), operation=args.get('operation'))
            if budget_stop:
                return pause(state, budget_stop)
        if action == 'lookup_issue':
            return routing.lookup(self, args.get('symptoms', []), args.get('observed_stage', stage))
        if action == 'consult_role':
            target = args['role']
            if target not in ('mm', 'trellis', 'assembly') or not state.data['pending']:
                raise ValueError('Global consultation requires a specialist and pending coordination')
            symptoms = args['symptoms']
            import re
            if not symptoms or any(not isinstance(tag, str) or not re.fullmatch('[a-z][a-z_0-9]{0,59}', tag) for tag in symptoms):
                raise ValueError('Consultation forwards semantic tags, not arbitrary B dimensions or external data')
            method_refs, target_stage = routing.consultation(self, target, args)
            target_stage = target_stage or next((name for name in reversed(STAGES) if OWNERS[name] == target and state.latest(name)),
                next(name for name in STAGES if OWNERS[name] == target))
            self.forward_evidence(target, args.get('evidence_ids', []))
            state.data['consultation'] = dict(role=target, stage=target_stage, symptoms=symptoms, method_refs=method_refs)
            state.commit()
            return dict(status='awaiting_specialist_advice')
        if action == 'return_advice':
            state.data['histories']['global'].append(dict(action='specialist_advice', result=dict(owner=role, **args)))
            state.data['consultation'] = None
            state.commit()
            return dict(status='advice_delivered', no_artifact_mutation=True)
        if action == 'retrieve_methods':
            conceptual = args.get('conceptual', False)
            if type(conceptual) is not bool or (conceptual and not state.spec.get('autonomous_tools_v1')):
                raise ValueError('Conceptual cross-type retrieval requires this run to enable autonomous_tools_v1')
            result = self.memory(role).query(stage or 'assembly', args.get('symptoms', []),
                state.spec['attachment_type'], routing.evidence_key(state), args.get('offset', 0), routing.excluded(state, role), conceptual=conceptual)
            seen = state.data.setdefault('knowledge_summaries_seen', [])
            keys = [object_hash([role, state.scope(), row['id'], row.get('method_version')]) for row in result['methods']]
            result['new_information'] = any(key not in seen for key in keys)
            seen.extend(key for key in keys if key not in seen)
            record = dict(role=role, scope=state.scope(), symptoms=args.get('symptoms', []), offset=args.get('offset', 0),
                next_offset=result['next_offset'], methods=[row['id'] for row in result['methods']])
            if conceptual:
                record['conceptual'] = True
            if record not in state.data['retrievals']:
                state.data['retrievals'].append(record)
            state.commit()
            return result
        if action == 'read_method':
            if ('id' in args) == ('ref' in args):
                raise ValueError('Read by id or versioned ref, not both')
            result = self.memory(role).detail(args.get('ref', args.get('id')), args.get('case_offset', 0))
            key = object_hash([role, state.scope(), result['id'], result.get('method_version'), result.get('content_hash'), args.get('case_offset', 0)])
            seen = state.data.setdefault('knowledge_details_seen', [])
            result['new_information'] = key not in seen
            if key not in seen:
                seen.append(key)
            routing.remember_reads(self, role, result)
            state.commit()
            return result
        if action == 'cross_role_index':
            library = self.memory(role).structured()
            if library:
                return dict(index=[dict(ref=row['ref'], owner=row['owner'], issue_codes=row['issue_codes'],
                    owner_stages=row['owner_stages'], record_kind=row['record_kind'])
                    for row in library.index()['entries'].values() if row['owner'] != 'global'],
                    detailed_other_role_memories_withheld=True, prefer='lookup_issue', new_information=False)
            return dict(index=read(self.memory_root / 'global/cross_role_index.json'), detailed_other_role_memories_withheld=True)
        if action == 'inspect_provenance':
            result = self.backend.provenance(role, **args)
            key = object_hash([role, result])
            seen = state.data.setdefault('provenance_seen', [])
            result['new_information'] = key not in seen
            if key not in seen:
                seen.append(key)
            state.commit()
            return result
        if action == 'read_diagnostic':
            result = self.backend.read_diagnostic(role, **args)
            key = object_hash([role, result['id'], result['code_sha256'], bool(result['program'])])
            seen = state.data.setdefault('diagnostic_reads', [])
            result['new_information'] = key not in seen
            if key not in seen:
                seen.append(key)
            state.commit()
            return result
        if action == 'execute_stage':
            if set(args) - {'stage', 'operation', 'parameters', 'plan', 'code', 'reuse_diagnostics'}:
                raise ValueError('Unknown execute_stage fields')
            return self.backend.execute(role, **args)
        if action == 'execute_known':
            entry = self.memory(role).lookup(args['id'])
            if not entry or not entry.get('executable') or entry.get('case_specific'):
                raise PermissionError('Method is not an executable method owned by this role')
            if stage not in entry.get('stages', []):
                raise ValueError('Known method does not apply at this stage')
            from knowledge.schema import applicable
            if not applicable(entry, stage, state.spec['attachment_type']):
                raise ValueError('A conceptual cross-type reference is not authorization to execute an incompatible method')
            self.memory(role).detail(entry['id'])
            current = state.latest(stage)
            evidence = current.get('receipt', {}).get('evidence', {}) if current else {}
            if entry['operation'] == 'collinear' and evidence.get('zero_area_faces') == 0:
                return dict(status='not_applicable', reason='Trusted zero-area count is zero')
            if entry['operation'] == 'shell' and evidence.get('components') not in (None, 2):
                return dict(status='not_applicable', reason='Old shell selector requires exactly two independent components')
            if entry['operation'] == 'exact_rays':
                return self.backend.diagnostic(role, kind='known', method=entry, parameters=args.get('parameters', {}))
            return self.backend.execute(role, stage, 'known', args.get('parameters', {}), args.get('plan'), method=entry)
        if action == 'review_stage':
            attempt = state.latest(args['stage'])
            verify(self.backend.root(attempt), attempt['files'])
            result = state.review(role, **args)
            if result['status'] == 'accepted':
                for experience in state.data['experiences']:
                    if experience['owner'] == role and attempt['id'] in experience['evidence_ids'] and self.certifiable_experience(experience):
                        self.memory(role).certify(experience['id'], [attempt['receipt']], case_ids=experience.get('case_ids'))
            return result
        if action in ('diagnose', 'inspect_B'):
            return self.backend.diagnostic(role, args.get('code'), 'inspect_b' if action == 'inspect_B' else 'numeric',
                reuse_diagnostics=args.get('reuse_diagnostics'), historical_attempts=args.get('historical_attempts'))
        if action == 'propose_region':
            if stage != 'repair' or state.latest('candidates')['status'] != 'accepted':
                raise ValueError('A-supported candidate acceptance required before region proposal')
            from regions import validate_proposal
            evidence = {row['id'] for row in state.data['diagnostics'] if row['status'] == 'completed' and row['scope'] == state.scope()}
            evidence.add(state.latest('candidates')['id'])
            evidence.update(row['preflight_id'] for row in task_card.region_failures(state))
            requested = dict(args['proposal'])
            if collaboration.enabled(state):
                requested['repair_plan'] = collaboration.plan(state, requested.get('repair_plan'))
            proposal = validate_proposal(requested, self.backend.model_hash(), evidence)
            signature = object_hash([state.scope(), proposal])
            previous = next((row for row in task_card.region_failures(state) if row.get('signature') == signature), None)
            if previous:
                return dict(status='region_preflight_rejected', evidence_id=previous['preflight_id'],
                    region_id=previous['region_id'], revision=previous['revision'], feedback=previous['feedback'],
                    cached=True, new_evidence=False)
            proposal['revision'] = len(state.data['regions']) + 1
            proposal.update(status='preflight_running', scope=state.scope(), signature=signature,
                preflight_id='region_preflight_%03d' % proposal['revision'])
            state.data['regions'].append(proposal)
            state.commit()
            source = self.backend.latest_root('repair')
            directory = state.directory / 'regions' / ('revision_%03d' % proposal['revision'])
            root = directory / 'workspace/cases' / state.spec['case_id']
            from common import copy_tree
            from structure_guard import preflight_feedback
            result = None
            try:
                copy_tree(source / 'outputs', root / 'outputs')
                (root / 'cache').mkdir(parents=True)
                status = self.backend.run_worker(root, dict(stage='repair', operation='region', region=proposal), 'region')
                if (root / 'structure_preflight.json').is_file():
                    result = read(root / 'structure_preflight.json')
                    proposal['structure_preflight'] = result
                if status:
                    error = read(root / 'failure.json') if (root / 'failure.json').is_file() else dict(worker_exit_code=status)
                elif state.spec.get('structure_protection_v1') and (not result or not result.get('passed')
                        or result.get('contract_hash') != object_hash(proposal['repair_plan']['structure_contract'])):
                    error = dict(reason='Missing, failed or mismatched independent structure preflight')
                elif not (root / 'region.jpg').is_file():
                    error = dict(reason='Region visualization is missing')
                else:
                    error = None
            except Exception as failure:
                error = dict(error_type=type(failure).__name__, reason=str(failure)[:2200])
            if error is not None:
                feedback = preflight_feedback(result, error)
                failure_key = object_hash([state.scope(), proposal['model_hash'],
                    {key: value for key, value in feedback.items() if key not in ('failed_features', 'contract_hash')},
                    [{key: value for key, value in row.items() if key != 'reason'} for row in feedback['failed_features']]])
                useful = not any(row.get('failure_key') == failure_key for row in state.data['regions'][:-1])
                proposal.update(status='preflight_rejected', feedback=feedback, feedback_hash=object_hash(feedback),
                    failure_key=failure_key, evidence_root=str(root))
                save(directory / 'preflight_feedback.json', feedback)
                state.commit()
                return dict(status='region_preflight_rejected', evidence_id=proposal['preflight_id'],
                    region_id=proposal['region_id'], revision=proposal['revision'], feedback=feedback, new_evidence=useful)
            proposal['image'] = str(root / 'region.jpg')
            proposal['status'] = 'awaiting_global_review'
            state.data['pending'] = dict(kind='region', region_id=proposal['region_id'], revision=proposal['revision'])
            state.commit()
            return dict(region=proposal, next_action='global_review_region', new_evidence=True)
        if action == 'review_region':
            pending = state.data['pending'] or {}
            if pending.get('kind') != 'region' or pending['region_id'] != args['region_id']:
                raise ValueError('No such pending region')
            region = next(row for row in reversed(state.data['regions']) if row['region_id'] == args['region_id'])
            if region['model_hash'] != self.backend.model_hash():
                raise ValueError('Region became stale')
            if collaboration.enabled(state):
                collaboration.approve_plan(state, region, args['accepted'], args.get('plan_checks'))
            region.update(status='approved' if args['accepted'] else 'rejected', review_reason=args['reason'])
            state.data['pending'] = None
            state.data['directive'] = args['reason']
            state.commit()
            return dict(region_status=region['status'], new_evidence=True)
        if action == 'approve_handoff':
            if collaboration.enabled(state) and (state.data['pending'] or {}).get('stage') == 'assembly':
                if args.get('accepted') or args.get('version_choice') == 'retain_preferred':
                    self.backend.version_source(state.latest('assembly').get('version_id'))
            state.approve_handoff(role, **args)
            return dict(status=state.data['status'], next_role=state.role(), new_evidence=True)
        if action == 'escalate':
            if 'downstream_feedback' in args:
                if role != 'assembly' or stage != 'candidates' or not collaboration.enabled(state):
                    raise PermissionError('Downstream feedback requires the enabled joint candidate stage')
                args = dict(args)
                record = collaboration.feedback(state, args.pop('downstream_feedback'))
                collaboration.record_feedback(state, record)
            state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=stage, **args)
            state.commit()
            return dict(status='awaiting_global_diagnosis')
        if action == 'rollback':
            evidence_ids = args.pop('evidence_ids', [])
            self.forward_evidence(OWNERS[args['target']], evidence_ids)
            state.rollback(role, **args)
            return dict(status='rolled_back', next_stage=state.next_stage(), new_evidence=True)
        if action == 'restore_version':
            if not collaboration.enabled(state) or not state.data['pending']:
                raise PermissionError('Version restoration requires pending global coordination in enabled v1')
            self.backend.version_source(args['version_id'])
            selected = collaboration.version(state, args['version_id'])
            prior_region = next(row for row in state.data['regions'] if row['region_id'] == selected['region_id'])
            state.rollback(role, 'repair', args['reason'], args['directive'])
            state.data['restore_offer'] = dict(version_id=args['version_id'], requires_new_region_approval=True,
                requires_independent_repair_and_assembly_checks=True,
                prior_region_for_reference_only=collaboration.public_region(prior_region))
            state.commit()
            return dict(status='restore_requires_fresh_plan', **state.data['restore_offer'], new_evidence=True)
        if action == 'resume_specialist':
            if not state.data['pending'] or state.data['pending']['kind'] not in ('escalation', 'no_progress', 'repeated_action', 'diagnostic_progress_review'):
                raise ValueError('Cannot bypass pending handoff or region review')
            if len(args['directive']) < 20:
                raise ValueError('A concrete changed next step is required')
            target = args.get('target_stage')
            if target is not None:
                from original_assembly_v1 import repair_entry_available
                if role != 'global' or target != 'repair' or not repair_entry_available(state):
                    raise PermissionError('Local repair entry requires accepted upstream/candidates and pending assembly coordination')
            stage = state.next_stage() or state.data['pending'].get('from_stage')
            if stage not in OWNERS:
                raise ValueError('No supported specialist stage; preserve accepted artifacts and resolve the pending review')
            self.forward_evidence(OWNERS[stage], args.get('evidence_ids', []))
            if target == 'repair':
                state.data['repair_requested'] = True
            state.data['directive'] = args['directive']
            state.data['pending'] = None
            state.commit()
            return dict(status='specialist_resumed', directive=args['directive'],
                **(dict(target_stage='repair', requires_region_and_plan_approval=True, upstream_preserved=True) if target else {}))
        if action == 'remember_experience':
            references = args.pop('evidence_ids')
            valid = {row['id'] for row in state.data['attempts'] if row.get('status') not in ('running', 'invalidated')}
            valid |= {row['id'] for row in state.data['diagnostics'] if row.get('status') == 'completed' and row.get('scope') == state.scope()}
            if not references or not set(references).issubset(valid):
                raise ValueError('Experience needs recorded evidence')
            entry = dict(args, owner=role, stages=[] if role == 'global' else [name for name in STAGES if OWNERS[name] == role])
            if args.get('method_ref'):
                entry['stages'] = self.memory(role).lookup(args['method_ref']).get('stages', [])
            record = self.memory(role).remember(entry, dict(run=str(state.directory), references=references, scope=state.scope()))
            state.data['experiences'].append(dict(owner=role, id=record['id'], evidence_ids=references,
                case_ids=[record['evidence_case_id']] if record.get('evidence_case_id') else None, execution_backed=False))
            state.commit()
            return dict(id=record['id'], maturity=record['maturity'])
        if action == 'pause_task':
            if role != 'global':
                state.data['pending'] = dict(kind='escalation', source_role=role, from_stage=stage,
                    reason=args['reason'], suggested_action='Global diagnose the blocker before deciding whether to stop')
                state.commit()
                return dict(status='awaiting_global_stop_or_rework_decision')
            import workflow_bounded_recovery_v1 as bounded
            if bounded.enabled(state):
                bounded.stop(state, args['reason'])
            else:
                state.data.update(status='paused_needs_evidence', stop_reason=args['reason'])
            state.commit()
            return dict(status=state.data['status'])
        raise ValueError('Unknown action')

    def live(self):
        for filename, checksum in read(self.state.directory / 'release.json')['files'].items():
            if digest(filename) != checksum:
                raise ValueError('Frozen runtime changed: ' + filename)
        for side in ('A', 'B'):
            verify(self.state.directory / ('input_' + side), read(self.state.directory / 'inputs.json')[side])
        for role, checksum in read(self.state.directory / 'release.json')['role_catalogs'].items():
            if digest(self.memory_root / role / 'catalog.json') != checksum:
                raise ValueError('Frozen role catalog changed')
        from knowledge.store import verify_snapshot
        verify_snapshot(self.memory_root, self.state.data.get('memory_snapshot'))
        if self.state.data['status'] != 'active':
            raise ValueError('No automatic restart after pause')
        if any(row['status'] in ('reserved', 'started', 'uncertain') for row in self.state.data['transactions']):
            raise ValueError('Uncertain previous call/tool; reconcile it before restarting')
        sys.path.append(str(SUP / 'ball_socket_mm_v1'))
        transport_module = load('four_astra_transport', SUP / 'slot_slider_independence_v1/agent_transport.py')
        transport_options = {}
        if self.state.spec.get('transport_retry_v1'):
            from resource_budget import check
            transport_module = load('four_bounded_transport', HERE / 'agent_transport_v1.py')
            transport_options['budget_guard'] = lambda: check(self.state)
            if self.state.spec.get('verified_provider_route_v1'):
                from provider_route_v1 import Session
                transport_options['session_factory'] = Session
        transports = {role: transport_module.Transport(self.state.directory / 'agents' / role,
            None, None, soft_limits=dict(model_requests=20, known_tokens=160000), **transport_options) for role in ROLES}
        while self.state.data['status'] == 'active':
            from resource_budget import check, pause
            budget_stop = check(self.state)
            if budget_stop:
                pause(self.state, budget_stop)
                self.usage()
                break
            role = self.state.role()
            transaction = dict(id=len(self.state.data['transactions']), role=role, status='reserved', started_at=time.time())
            self.state.data['transactions'].append(transaction)
            self.state.commit()
            try:
                response = transports[role].request(self.snapshot(role), [tool(role, bool(self.state.data.get('consultation')))])
                from decision import parse_decision, rejection
                try:
                    action, args = parse_decision(response, role,
                        ADVISORY_ACTIONS if self.state.data.get('consultation') else actions(role))
                except (ValueError, TypeError, KeyError) as error:
                    result = rejection(error)
                    transaction.update(status='completed', action='malformed_decision', result=result, finished_at=time.time())
                    self.state.data['histories'][role].append(dict(action='malformed_decision', arguments={}, result=result))
                    self.state.progress(self.state.scope(), 'malformed_decision', result)
                    self.usage()
                    continue
                before = self.state.scope()
                signature = object_hash(['v11_engaged_slab_validation', role, before, action, args])
                transaction.update(status='started', action=action, arguments=args, signature=signature)
                self.state.commit()
                previous = next((row for row in self.state.data['transactions'][:-1]
                    if row.get('signature') == signature and row['status'] == 'completed'), None)
                count = self.state.data['repeated'].get(signature, 0) + 1
                self.state.data['repeated'][signature] = count
                try:
                    if previous is not None:
                        result = dict(previous['result'], cached=True, new_evidence=False, new_information=False)
                    else:
                        result = self.execute(role, action, args)
                except Exception as error:
                    result = dict(status='rejected_by_controller', reason=str(error)[:2200], error_type=type(error).__name__)
                transaction.update(status='completed', result=result, finished_at=time.time())
                self.state.data['histories'][role].append(dict(action=action,
                    arguments={key: value for key, value in args.items() if key != 'code'}, result=compact(result)))
                if count >= 3 and self.state.data['status'] == 'active':
                    self.state.data['pending'] = dict(kind='repeated_action', reason='Three identical actions on unchanged evidence')
                self.state.progress(before, action, result)
                self.usage()
            except Exception as error:
                transaction.update(status='uncertain' if transaction['status'] == 'started' else 'failed',
                    error_class=type(error).__name__)
                self.state.data.update(status='paused_transport_or_controller', stop_reason=str(error)[:1400])
                self.state.commit()
                self.usage()
                raise
        if self.state.data['status'] == 'complete':
            self.certify_experience()
        self.publish_experience()
        return self.state.data['status']

    def publish_experience(self):
        import fcntl
        with (HERE / 'memory/publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._publish_experience_locked()

    def _publish_experience_locked(self):
        from knowledge.store import Library, available, initialize
        if available(HERE / 'memory') and not available(self.memory_root):
            save(self.state.directory / 'memory_publication.json', dict(published=False, source_evidence_retained=True,
                reason='Legacy snapshot is not written over the structured master. Explicitly migrate a new run; do not mutate the old run memory.'))
            return
        if available(self.memory_root):
            initialize(HERE / 'memory')
            result = Library(HERE / 'memory').publish_from(Library(self.memory_root))
            save(self.state.directory / 'memory_publication.json', result)
            return
        from common import copy_tree
        for role in ROLES:
            for path in (self.memory_root / role / 'learned').glob('*/record.json'):
                record = read(path)
                destination = HERE / 'memory' / role / 'learned' / path.parent.name / 'record.json'
                program = path.parent / 'program.py'
                if program.exists():
                    copy_tree(program, destination.parent / 'program.py')
                    record['code_path'] = str(destination.parent / 'program.py')
                save(destination, record)
        index = []
        for role in ROLES:
            if role != 'global':
                index += [dict(id=row['id'], owner=role, tags=row.get('tags', [])) for row in RoleMemory(HERE / 'memory', role).entries()]
        save(HERE / 'memory/global/cross_role_index.json', index)

    def certify_experience(self):
        for experience in self.state.data['experiences']:
            if not self.certifiable_experience(experience):
                continue
            receipts = [row['receipt'] for row in self.state.data['attempts']
                if row['id'] in experience['evidence_ids'] and row['status'] == 'accepted']
            if receipts:
                self.memory(experience['owner']).certify(experience['id'], receipts, completed=True, case_ids=experience.get('case_ids'))

    def usage(self):
        totals = {}
        for role in ROLES:
            path = self.state.directory / 'agents' / role / 'api_ledger.json'
            ledger = read(path) if path.exists() else []
            totals[role] = dict(calls=len(ledger), reported_tokens=sum(row.get('usage', {}).get('total_tokens', 0) for row in ledger),
                missing_usage=sum('usage' not in row for row in ledger))
        save(self.state.directory / 'resource_usage.json', dict(roles=totals,
            total_calls=sum(row['calls'] for row in totals.values()),
            reported_tokens=sum(row['reported_tokens'] for row in totals.values()),
            policy='soft_totals_shared_no_progress_guards', main_session_tokens_included=False))
