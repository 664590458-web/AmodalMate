import copy
import json

from common import OWNERS, object_hash
from geometry_consistency_v1 import INSTRUCTIONS as GEOMETRY_CONSISTENCY
from workflow_efficiency_v1 import pack, unpack
import workflow_actions_v1 as actions
import workflow_metrics_v1 as metrics


INSTRUCTIONS = '''You are the scheduled specialist in the same four-role v1 system, not the main coding assistant.
Return exactly one of the advertised structured tools. Only current inspected evidence and frozen budgets authorize actions.
Images and current failing measurements are evidence; a successful tool call is not geometric acceptance.
Read the actual images before review, use the current artifact token and every exact rubric key. Never approve a failed check.
The controller batches mechanical preparation/execution/inspection, not decisions or unseen-result reviews.
Work bundles stop at errors, new review points, consultation and role boundaries. Do not replay successful partial steps.
Global handoffs exist after MM, solid and final assembly only. Candidate and repair reviews stay within assembly.
Task cards are advisory: an empty reported obstacle is allowed, and a rejected card update does not undo a legal main action.
Keep supported facts separate from hypotheses. Uncertain local details are acceptable only while the main body remains coherent.
Missing principal surfaces/openings, distorted silhouettes and large attached sheets require supported geometry repair or rework.
Do not demand GT fidelity or exact original proportions. B-guided section/interface fitting is allowed with the existing approved
plan and region; preserve recognizable meaningful body/opening structure. Immutable B, source units, current permissions,
collision/contact/export checks and real visual review remain mandatory. No numerical threshold relaxation or fabricated passes.
Numerically supported dimension mismatch may go directly through escalation and global rollback to repair; a full failed rigid
assembly is NOT a prerequisite. Preserve the original candidate and report uncertainty; absence of fit alone does not prove upstream fault.
Consult supplied owner/id method references directly and check current applicability; do not endlessly search synonyms. Memory stores
current reusable methods/code, not old case workspaces. Explicit method_ref updates that method; a different route is a new method.
Action schemas specify exact nested fields. On a field error, fix those fields, not the artifact or host code. Handoff approval exists only
after a successful specialist review creates a pending handoff; an escalation is not a handoff. Specialists escalate blockers to global;
only global may attach resume_plan or repair_disposition. Global deferred alternatives return to global, not directly to a specialist.
Infrastructure and program faults call for local recovery, not regeneration or editing a usable mesh. Correct actual code/field errors
using the returned measurements and stderr. Repeated identical failures need a distinct supported route, not mere rephrasing.
The default solid executor is now frozen GPU parity solidification: original 1/1024 pitch, CPU ray intersections,
CUDA grid voting/closing, and unchanged final extraction/export checks. It is not UDF narrow-band remeshing.
The former 512M dense-grid guard is superseded by bounded GPU admission; the 24M active-cell guard remains.
For a historical workload failure, global may resume the owner or roll back to solid for this supported default route.
An awaiting_review failed receipt must still be reviewed before a new attempt; never approve missing geometry or
request reinspection of a solid that was never produced. Choose a fresh default solid attempt with current evidence
and a rework plan, not a speculative geometry edit merely to fit the old computational guard. GPU resource failures
require changed resource availability, not shape regeneration. Material-structure and handoff review remain mandatory.
Solid compaction is a separate preservation optimization, not a repair of unsupported solidification material.
An unapplied compaction retains the original solid; it does not itself reject the body's material structure or justify regeneration.
The trusted compactor uses bounded surface displacement, local component/hole checks and bidirectional material differences.
Its material budget is surface/scale-aware with a one-part-per-million volume cap, NOT the relation-demo collision allowance.
Only this frozen compaction policy changes; specialists must not override thresholds or approve failed preservation checks.
Interrupted compaction retains checksummed candidates and stage results; use advertised recovery, never replay generation blindly.
Diagnose one named unresolved region/question at a time. State the hypothesis, supporting current artifact and resolving measurement.
Reuse retained intersections through reuse_diagnostics ONLY for unchanged geometry and advertised eligible IDs.
On a changed mesh, read_diagnostic(include_code=true) can supply the old program to adapt and run fresh; it does NOT
make its old arrays current. historical_attempts provides a labelled comparison, not current validation. Do not submit stale IDs.
Classify findings as resolved, confirmed defect, or still uncertain; do not repeatedly reopen a resolved question without changed evidence.
After a local edit, recheck affected regions and required global integrity. Historical region evidence is NOT validation of a changed mesh.
Keep diagnostic_progress_index as an additive navigation aid; full current context and original evidence remain authoritative.
Component count alone never authorizes deletion; projected rear walls are not proof of filled openings. No automatic timer-based rejection.
Evidence-led solid re-review is available after new own-role current diagnostics: review the SAME rejected artifact with
review_evidence_ids and solid_audit. Do not create a new mesh just to obtain another review token. Prior verdicts remain history.
Before the first review after an edit, diagnose the changed target and protected/global structure if the existing receipt and views
are insufficient. A novel solid execute_stage may include post_edit_diagnosis:{code,historical_attempts}; the controller measures
the produced mesh before returning, without accepting it. A failed diagnostic never requires repeating the successful edit.
After repeated solid rejections, solid_audit must cover the principal openings and supported walls in a common frame, not only
the last little cutter. List named regions with location, status, current evidence_ids and a concrete resolution_check; preserve
stable region names across reviews. coverage states which major openings were checked and limitations; global_integrity states
supported rim/wall/tab and remote-preservation evidence. Separate acceptable surface roughness or rear-wall projection from
confirmed obstruction and uncertain geometry. Ordinary roughness alone is not a rejection reason when main shape is coherent.
All unresolved principal material contradictions must remain uncertain/confirmed_defect; neither may accompany an approving verdict.
Before another local cut, first obtain a current review audit identifying a confirmed defect and cite that region's evidence in
the rework plan. Establish its full bounded extent and source protection, not just a few sampled points or a blanket box deletion.
If coverage is missing, diagnose/re-review rather than cut. If the same whole-body discrepancy persists despite successful local
cuts, use a supported alternate repair/solidification route through existing global escalation, not an unbounded tiny-cut loop.
The default processes ONE case continuously, including alternate routes and delivery, before starting the next case. No time rotation.
All usage remains cumulative; never reset budgets or ask the main session to supply an individual solver. Successful new measurements
may continue; preparation, reused evidence and failed programs do not consume a small fixed geometry-diagnosis allowance.
The snapshot contains current contracts plus read_context references for authorized detail. Resolve $snapshot_ref using shared_values in
the SAME message; reading a detail cannot grant cross-role/B/GT access. Stale content hashes require a new snapshot.
Sandbox diagnosis reads /input/inputs and /input/outputs, writes /work/diagnosis.json (object, at most 4 MiB).
Keep findings concise; large face/index arrays are retained separately and summarized with exact current-run references, not discarded.
Available numeric imports: numpy, scipy, trimesh, networkx, PIL, manifold3d, embreex, shapely. No package installation inside the sandbox.
Mesh proposals write /work/repaired.npz;
candidates write /work/candidates.json; assembly proposals write /work/poses.json. Proposal code cannot edit B or the host filesystem.
Use actual current dimensions/support, not historical case constants. Novel code remains available for genuinely new geometry.
'''

ROLE_INSTRUCTIONS = {
    'mm': '''Choose the generation prompt yourself from observed A and the mask; keep it concise. Preserve RGB outside the original mask.
Review actual completion, not prompt wording. For supported main-body defects use the advertised mm_geometry_reasoning_contract,
including agent-written correction code when appropriate; the slot adapter is not the whole capability. Preserve corrected/original
images and uncertainty. Do not access raw B/GT; explicit current global B guidance remains advisory, not hidden truth.''',
    'trellis': '''Compare current multiview mesh renders against the accepted MM image. Inspect/clean open edges and layers before
declaring the body irreparable; connected defects may require supported mesh geometry repair, not indiscriminate component deletion.
Preserve native units and meaningful body/openings. Use the advertised mesh repair tools; targeted regeneration needs evidence.''',
    'assembly': '''Use A and complete B jointly after accepted solid handoff. Discover measured supported interfaces and list the
required connection relations before expensive search. Missing hole correspondence cannot be replaced by planar contact alone.
Freeze joint candidates using downstream_feedback; define current acceptance with requirements and targeted counterexamples.
The /work/candidates.json object has EXACTLY schema:"agent_relation_v1", reason:<text>, candidates:<1..4 entries>.
Each entry has exactly id, hypothesis, A_features, B_features, constraints. connection_plan is a review_stage argument,
NEVER an extra field in candidates.json. Submission-contract failures with tool_executed=false create no stage attempt:
correct the reported field/code and resubmit; do not diagnose unchanged meshes or invent review evidence for an unexecuted submission.
Acceptance registration is ONLY at assembly, AFTER accepted joint candidates and any approved repair. An absent evidence_token
at candidates/repair is expected: execute/review candidates first, not ask global to issue a token. At assembly use the advertised
evidence_token, definition and code. Measurement code reads /input/request.json
and readonly named .npz meshes, emits /work/measurements.json with values and actual A_faces/B_faces, never pass flags.
A_faces and B_faces each require 1..512 unique integer indices in the actual supplied mesh. Cite measurement-specific
supporting faces, not list(range(total_faces)); never arbitrarily truncate a support set, fabricate indices or relax thresholds.
You may import /input/v1_measurements.py: plane_from_faces, planar_support, vector_angle_degrees, plane_separation, axis_relation,
paired_distances, paired_hole_offsets, section_clearance. Supply evidence-supported seeds/pairing/selection tolerances; these primitives
measure, they do not choose the correct connection or acceptance intervals. Blind frames and targeted negative controls still apply.
Use work_bundle register_and_execute to register a complete method then submit the already specified pose proposal; no automatic approval.
At repair propose_region includes cause/change/preserve/validation/execution and needs global review. No numeric material-budget gate.
Use the exact nested proposal schema; preserve/validation are lists of one to five strings. Novel repair execution is exactly
operation:"novel", code:<program>, reuse_diagnostics:[] or cited IDs, not a free-text execution description.
After repair review, proceed directly to assembly. Assembly comparison has fit=unknown without a measured baseline.''',
    'global': '''Confirm supported responsibility and route via existing consult/rollback/resume actions. No geometry editing or
threshold overrides. Use actual body images and permitted B partner evidence for MM/solid handoffs, with body_assessment/partner_review.
Forward only evidence authorized for the recipient; raw B is never forwarded to MM/TRELLIS. Combined repair plan/region approval is one
action. Final approval needs version_choice and acceptance_review covering every required connection, not merely static contact.
When a route lacks current evidence, choose a specific diagnostic or supported alternative. pause_task may carry a different supported
resume_plan, which continues the SAME case before the next sample; absent an actionable route, record unresolved rather than false success.''',
}

DETAIL_KEYS = {'historical_audit_available', 'mm_prompt_context', 'history', 'knowledge_summaries_seen',
    'knowledge_details_seen', 'source_files', 'all_records', 'files', 'source_hashes', 'artifact_files'}
CODE_KEYS = {'code', 'program', 'source_code', 'original_code', 'previous_code'}


def basis(state):
    return object_hash(dict(scope=state.scope(), current=state.data['current'], pending=state.data.get('pending'),
        diagnostics=[(row['id'], row.get('result_hash')) for row in state.data.get('diagnostics', [])]))


def diagnostic_progress_index(state, role):
    from workflow_diagnostics_v1 import current_trial
    return [dict(id=row['id'], stage=row.get('stage'), status=row.get('status'),
        result_hash=row.get('result_hash'), same_scope=row.get('scope') == state.scope(),
        reusable_current_geometry=current_trial(state, row, role),
        reused_diagnostics=row.get('reused_diagnostics', []),
        instruction='Read existing evidence before repeating; same_scope alone is not a geometric acceptance certificate')
        for row in state.data.get('diagnostics', []) if row.get('owner') == role]


def review_lifecycle(state, role):
    stage = state.next_stage()
    if not stage or role not in ('global', OWNERS[stage]) or state.data.get('consultation'):
        return None
    current = state.latest(stage) if hasattr(state, 'latest') else None
    from workflow_diagnostics_v1 import rereview_option
    rereview = rereview_option(state, role)
    ready = bool(current and current.get('status') == 'awaiting_review') or rereview['available']
    return dict(stage=stage, owner=OWNERS[stage], review_ready=ready,
        evidence_led_rereview=rereview if stage == 'solid' else None,
        token_issuer='Successful stage dispatch and independent inspection, never a global token-issuance action.',
        next_step=('Review the actual current receipt and images using its artifact_hash; a failed check stays failed.'
            if ready else 'Diagnose as needed; for a rejected solid new current evidence permits re-review without editing. '
            'Otherwise execute the current stage to produce a reviewable artifact. '
            'No review token is required to propose or inspect it.'),
        candidate_rule=('target_identity reviews the executed candidate artifact, not a prerequisite to writing '
            'candidates.json. Producing a proposal is not acceptance. Acceptance registration has its own later '
            'evidence_token at assembly. Keep unsupported interface hypotheses unresolved.' if stage == 'candidates' else None),
        automatic_acceptance=False)


def project(messages, state, role):
    from workflow_evidence_v1 import artifact_guidance
    import full_current_context_v1 as full_context
    import assembly_objective_v1 as objective
    complete = full_context.enabled(state)
    delivered = copy.deepcopy(messages)
    details = {}

    def detail(value, label):
        checksum = object_hash(value)
        identity = 'detail_' + object_hash([label, checksum])[:20]
        details[identity] = dict(content_hash=checksum, label=label, value=value)
        return dict(context_detail=dict(id=identity, content_hash=checksum, label=label),
            note='Authorized detail available via read_context; not omitted from the run.')

    def visit(value, path=()):
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                label = '.'.join((*path, key))
                if key in DETAIL_KEYS or key in CODE_KEYS and isinstance(child, str) and len(child) > 300:
                    reference = detail(child, label)
                    result[key] = visit(child, (*path, key)) if complete else reference
                    if not complete and key == 'history' and isinstance(child, list):
                        result['recent_outcomes'] = [dict(action=row.get('action'), result=visit(row.get('result', {})))
                            for row in child[-3:]]
                else:
                    result[key] = visit(child, (*path, key))
            return result
        if isinstance(value, list):
            return [visit(child, path) for child in value]
        return value

    before = sum(len(row.get('text', '')) for row in messages[1]['content']) + len(messages[0]['content'])
    for row in delivered[1]['content']:
        if row.get('type') not in ('input_text', 'text'):
            continue
        try:
            value = json.loads(row['text'])
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and value.get('format') == 'workflow_efficiency_v1':
            value = unpack(value)
        transformed = visit(value)
        if isinstance(transformed, dict) and transformed.get('role') == role:
            progress = diagnostic_progress_index(state, role)
            if progress:
                transformed['diagnostic_progress_index'] = progress
        if isinstance(transformed, dict) and state.spec.get(objective.KEY):
            transformed['assembly_objective'] = objective.validate(state.spec[objective.KEY])
        if not complete and isinstance(transformed, dict) and transformed.get('role'):
            transformed['scheduler_contract']['next_action'] = (
                'Use current permitted actions; before expensive assembly choose a supported rigid attempt or route a measured mismatch to repair.')
        row['text'] = json.dumps(transformed if complete else pack(transformed), ensure_ascii=False, separators=(',', ':'))
    inherited = (messages[0]['content'] + '\n' + full_context.INSTRUCTIONS + '\nCURRENT WORKFLOW OVERRIDES:\n') if complete else ''
    delivered[0]['content'] = inherited + INSTRUCTIONS + '\nYOUR ROLE: ' + role + '\n' + ROLE_INSTRUCTIONS[role] + (
        '\nUse render_views for named current A meshes with shared-camera shaded and silhouette views; '
        'it is a trusted read-only tool, not an import available inside custom diagnostic scripts. '
        'For a bound resource-failed inspector after completed generation, reinspect_stage is available even '
        'before body review: it obtains a fresh independent receipt without requiring a verdict on unseen geometry. '
        'Global resumes the owner to use that action; global never approves it as geometry success. '
        'A general schema correction is not a geometry defect; preserve the usable models.')
    import workflow_rollback_v1 as upstream
    import geometry_candidate_v1
    if geometry_candidate_v1.enabled(state):
        delivered[0]['content'] += '\n' + geometry_candidate_v1.INSTRUCTIONS
    if upstream.enabled(state):
        delivered[0]['content'] += '\n' + upstream.instructions(state)
    from interface_access import b_available
    can_see_pair = role in ('assembly', 'global') and b_available(state, 'assembly')
    if can_see_pair:
        from authored_acceptance_v1 import INSTRUCTIONS as acceptance_instructions
        delivered[0]['content'] += '\nFULL CURRENT ACCEPTANCE REGISTRATION AND EXECUTION CONTRACT:\n' + acceptance_instructions
    if GEOMETRY_CONSISTENCY not in delivered[0]['content']:
        delivered[0]['content'] += '\n' + GEOMETRY_CONSISTENCY
    delivered[0]['content'] += (
        '\nApply this geometry consistency policy to protected and outside-region mesh coordinates, including '
        'legacy validation wording requiring exact native identity. Coordinate comparisons must use finite, '
        'shape-compatible arrays and explicit unit-aware numerical allowances from the current independent checks, '
        'not literal equality or an unexplained default relative tolerance. Preserve raw mismatch measurements. '
        'If current independent preservation/region checks pass and measured differences are established as '
        'normal floating-point roundoff, that coordinate-only discrepancy is non-blocking; do not demand '
        'a native-copy executor, a new geometry proposal, or proof of which conversion line introduced it. '
        'This does not convert missing or failed independent checks into passes, change approved edit scope, '
        'or waive topology, collision, contact, source-binding, export or final assembly checks.')
    if state.spec.get(objective.KEY) and objective.is_demo(state.spec[objective.KEY]):
        delivered[0]['content'] += '\n' + objective.INSTRUCTIONS
    available_evidence = __import__('task_card').evidence(state)
    owned = {row['id'] for row in state.data.get('diagnostics', []) if row['owner'] == role}
    evidence_ids = [identity for identity, row in available_evidence.items()
        if role == 'global' or identity in owned or OWNERS.get(row.get('stage')) == role]
    guard = state.data.get('workflow', {}).get('route_guard')
    feedback = state.data.get('workflow', {}).get('contract_feedback')
    if feedback and (feedback.get('scope') != state.scope() or role not in (feedback.get('owner'), 'global')):
        feedback = None
    delivered[1]['content'].append(dict(type='input_text', text=json.dumps(dict(
        workflow_actions=actions.available(state, role),
        review_lifecycle=review_lifecycle(state, role),
        upstream_recovery=upstream.option(state) if upstream.enabled(state) and role == 'global' else None,
        bounded_recovery=__import__('workflow_bounded_recovery_v1').public_context(state, role)
            if __import__('workflow_bounded_recovery_v1').enabled(state) else None,
        current_evidence_ids=evidence_ids,
        forwarded_artifacts=artifact_guidance(state, role),
        failure_route=guard if guard and role in (guard.get('owner'), 'global') else None,
        action_contract_feedback=feedback,
        connection_plan=state.data.get('workflow', {}).get('connection_plan') if can_see_pair else None,
        connection_plan_contract=__import__('workflow_connection_v1').contract() if can_see_pair else None,
        scheduling='One case to terminal result; no rotation by default, cumulative usage retained.'), ensure_ascii=False)))
    after = sum(len(row.get('text', '')) for row in delivered[1]['content']) + len(delivered[0]['content'])
    images_before = [row for row in messages[1]['content'] if row.get('type') == 'input_image']
    images_after = [row for row in delivered[1]['content'] if row.get('type') == 'input_image']
    if images_before != images_after:
        raise AssertionError('Context projection changed evidence images')
    metrics.update(state.directory, 'context_projection', original_text_characters=before,
        delivered_text_characters=after, images_preserved=True)
    return delivered, dict(basis=basis(state), role=role, details=details)


def read_detail(record, state, role, identity, checksum):
    if role != state.role() or record.get('role') != role or record.get('basis') != basis(state):
        raise PermissionError('Context detail is not authorized for this current role/evidence')
    value = record['details'].get(identity)
    if not value or value['content_hash'] != checksum or object_hash(value['value']) != checksum:
        raise ValueError('Context detail changed; reread the current snapshot')
    return dict(id=identity, content_hash=checksum, content=copy.deepcopy(value['value']),
        new_evidence=False, geometry_acceptance=False)
