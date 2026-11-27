import copy
import json
from pathlib import Path
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
from execution_reliability_v1 import Controller as ReliableController, LOCK, initialize_reliability
import resource_budget
import task_card
from body_partner_evidence_v1 import image_message, partner_evidence
import mm_regularity_review_v1 as regularity


POLICY = 'body_repair_guidance_v1'
FILES = ('body_repair_guidance_v1.py', 'body_partner_evidence_v1.py', 'run_body_repair_guidance_v1.py',
         'ops/launch_body_repair_guidance_v1.py', 'ops/confirmed_body_repair_guidance_v1.py',
         'ops/serial_body_repair_v1.py', 'protocols/body_repair_guidance_v1.md', 'mm_regularity_review_v1.py')
BODY_STAGES = ('mm', 'trellis', 'cleanup', 'solid')
BASE_BUDGET_CHECK = resource_budget.check
BASE_B_EXPOSED = task_card.b_exposed
INSTRUCTIONS = '''Main-body preservation and repair routing for this explicitly enabled four-role v1 run:
This clarifies and overrides over-broad UNKNOWN-detail interpretations. Tolerate plausible LOCAL details only while the main body remains coherent: small fasteners, seams or markings are not grounds for rejection merely because hidden. A large crescent recess, broken principal contour, changed main plane, absent supported opening, or large attached sheet is a MAIN-BODY issue, not an exempt unknown detail. Do not require GT fidelity, a fixed proportion/material budget or removal of every unsupported detail. B-guided dimensional/interface fitting remains allowed.
At the existing MM/TRELLIS/cleanup/solid review_stage, include body_assessment={classification:"consistent"|"local_detail"|"main_shape_defect"|"unresolved",evidence:"brief comparison of actual visible structure and current result",repair_action:"none"|"mm_geometry_prior"|"mesh_geometry"|"diagnose_geometry"|"targeted_regeneration",repair_reason:"required only when choosing regeneration over repair"}. Explain why a tolerated local detail does not change main structure. A main_shape_defect or unresolved main-body judgment cannot pass the body verdict. Review/reject the CURRENT artifact first, then repair it; rejected is not a terminal task outcome.
MM: a visibly supported regular-body defect should enter geometry_prior (agent_geometry_v1, with your own proposal script) after review rejection, not pass as UNKNOWN and not automatically consume another diffusion generation. Fit relations from observed A; use any explicit current global_partner_guidance as B-informed constraints/hypotheses, never as hidden A GT. You still own inference, script, validation and visual comparison. If geometry evidence is insufficient, use a targeted diagnosis; do not force a stock shape.
TRELLIS: after rejecting a spurious sheet/protrusion or distorted supported geometry, prioritize a bounded mesh repair proposal using accepted MM plus current 3D views. execute_stage(stage=current TRELLIS-owned mesh stage,operation="novel",code=...,plan=...) writes /work/repaired.npz from current /input/outputs; execute_known can use an applicable measured method. This works even when raw TRELLIS generation allowance is exhausted. CPU edits are NOT new GPU generations; total time/request/token and no-progress bounds still apply. Retrieve your method library, cite current rejected output and specific preservation/checks in the existing plan. Connectivity alone is not semantic separation; connected defects can use supported local trimming/plane fitting, but never blindly delete the largest component or replace the whole body with an unsupported primitive. If safe isolation is unclear, inspect the specific junction and then propose a trial. Regenerate only with a concrete reason repair is unsuitable and remaining generation budget. A failed local method does not prove all geometric repair impossible.
Global: the existing upstream handoff now includes actual complete B rendered alone, not GT assembly. Use its observed mating surfaces/openings and visible A to help judge the main body. At approve_handoff for MM/solid include body_assessment as above and partner_review={token:global_partner_evidence.token,observations:[brief actual B facts],constraints:[supported or explicitly conditional implications for A],uncertainties:[limits/competing interpretations]}. Arrays allow 0..4 items; observations must be nonempty. B having a hole does not by itself prove A must have a matching hole, and current generated A being solid does not prove the task is a cap. Do not redefine the goal to make a flawed output pass. Treat B as a constraint, not an exact A template or A/GT pose.
Global can attach b_guidance with that same partner_review structure to its existing rollback(target="mm"), resume_specialist or consult_role(role="mm") action. It is bound to the current MM and B and delivered as audited global_partner_guidance, not raw B files/views. On a questionable MM handoff, prefer a single rollback with b_guidance and a concrete geometric correction directive, rather than approving and hoping TRELLIS will fix it. MM may escalate for B-informed assistance when it cannot resolve main-body ambiguity itself. Do not forward B files, GT or assembled poses to MM/TRELLIS; upstream results after this feedback are B-informed, NOT an A-only baseline. Global itself never edits geometry or writes MM repair code.
Global solid handoff must challenge any upstream main-body defect that has only been re-described as acceptable detail. For a geometry-related pause with an unresolved body defect include repair_disposition={attempted:bool,reason:"executed repair results or specific evidence/capability preventing a meaningful safe trial"}. Generation allowance exhaustion alone is not a reason to skip CPU repair. Rejecting an artifact is necessary; ending the task before considering supported repair is not. External-service/time exhaustion remains an execution failure, not proof repair failed.
No extra agent or routine approval round. Existing independent inspection, protected MM pixels, immutable B, hidden-GT isolation, role ownership, numeric checks and final assembly acceptance remain mandatory. This mechanism validates explicit decisions and evidence provenance, not a guaranteed visual classifier or guaranteed repair success.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        global_B_review=True, MM_raw_B_access=False, MM_global_B_guidance=True,
        generation_budget_excludes_CPU_repair=True, numeric_thresholds_changed=False)


def check_budget(state, stage=None, now=None, operation=None):
    if state.spec.get(POLICY) != policy_binding():
        return BASE_BUDGET_CHECK(state, stage, now, operation)
    result = BASE_BUDGET_CHECK(state, now=now)
    if result or not state.spec.get('resource_limits'):
        return result
    if stage in ('mm', 'trellis') and operation in (None, 'default'):
        count = sum(row['stage'] == stage and row.get('operation') == 'default' for row in state.data['attempts'])
        key = stage + '_attempts'
        limit = state.spec['resource_limits'][key]
        if count >= limit:
            return dict(limit=key, allowed=limit, observed=count)
    return None


def compact_text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 1200:
        raise ValueError(name + ' requires concise nonempty evidence')
    return value.strip()


def assessment(value, stage, accepting, regularity_required=False):
    fields = {'classification', 'evidence', 'repair_action', 'repair_reason'}
    if regularity_required:
        fields.add('regularity_review')
    if not isinstance(value, dict) or set(value) - fields:
        raise ValueError('Include body_assessment in the existing body review')
    result = {key: value.get(key) for key in ('classification', 'evidence', 'repair_action')}
    result['evidence'] = compact_text(result['evidence'], 'body evidence')
    if result['classification'] not in ('consistent', 'local_detail', 'main_shape_defect', 'unresolved'):
        raise ValueError('Classify local detail separately from main-body defects')
    if result['repair_action'] not in ('none', 'mm_geometry_prior', 'mesh_geometry', 'diagnose_geometry', 'targeted_regeneration'):
        raise ValueError('Choose an executable repair direction')
    if stage == 'mm' and result['repair_action'] == 'mesh_geometry':
        raise ValueError('MM corrects 2D with geometry_prior, not a mesh')
    if stage != 'mm' and result['repair_action'] == 'mm_geometry_prior':
        raise ValueError('Return to MM through global rollback for 2D correction')
    if result['classification'] in ('main_shape_defect', 'unresolved'):
        if accepting:
            raise ValueError('Main-body defect/uncertainty cannot be accepted as local detail; reject and route repair')
        if result['repair_action'] == 'none':
            raise ValueError('Body rejection requires a repair or targeted diagnostic direction')
    if result['repair_action'] == 'targeted_regeneration':
        result['repair_reason'] = compact_text(value.get('repair_reason'), 'why geometric correction is unsuitable')
    if regularity_required:
        result['regularity_review'] = regularity.validate(value, accepting)
    return result


def partner_review(state, value):
    if not isinstance(value, dict) or set(value) != {'token', 'observations', 'constraints', 'uncertainties'}:
        raise ValueError('Review actual B with token, observations, constraints and uncertainties')
    record = partner_evidence(state)
    if value['token'] != record['token']:
        raise ValueError('Partner evidence token is stale or not from actual B')
    result = dict(token=record['token'], B_sha256=record['B_sha256'])
    for key in ('observations', 'constraints', 'uncertainties'):
        items = value[key]
        if not isinstance(items, list) or len(items) > 4 or (key == 'observations' and not items):
            raise ValueError('Use at most four concise B claims per field, with actual observations')
        result[key] = [compact_text(item, key) for item in items]
    return result


def current_guidance(state):
    record = state.data.get('global_partner_guidance')
    current = state.latest('mm')
    if (not record or not current or record['source_attempt'] != current['id']
            or record['source_hash'] != current.get('artifact_hash')):
        return None
    if record['B_sha256'] != digest(state.directory / 'input_B/B_full.ply'):
        raise ValueError('B changed since global guidance')
    return copy.deepcopy(record)


def repair_option(state):
    stage = state.next_stage()
    current = state.latest(stage) if stage else None
    if not current or current['status'] not in ('rejected', 'invalidated') or stage not in BODY_STAGES:
        return None
    if (current['status'] == 'rejected'
            and current.get('body_assessment', {}).get('classification') in ('consistent', 'local_detail')):
        return None
    return dict(source_attempt=current['id'], stage=stage,
        operation='geometry_prior' if stage == 'mm' else 'novel',
        parameters={'prior': 'agent_geometry_v1'} if stage == 'mm' else {},
        CPU_only=True, consumes_GPU_generation_allowance=False,
        output='/work/proposal.json' if stage == 'mm' else '/work/repaired.npz',
        requires='Own method retrieval, evidence-grounded plan and agent code; independent inspection and review still required',
        global_pending=bool(state.data['pending']))


class BodyReviewMixin:
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Body/B-guided review requires an explicitly initialized NEW v1 run')
        super().__init__(directory)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen body-review policy changed')
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        context = dict(body_review_policy=policy_binding(), geometric_repair_option=repair_option(self.state))
        if role in ('mm', 'global') and regularity.enabled(self.state):
            messages[0]['content'] += '\n' + regularity.INSTRUCTIONS
            context['mm_regularity_review'] = dict(policy=regularity.binding(),
                required_at=['mm.review_stage', 'global.approve_handoff(stage=mm)'],
                body_assessment_field='regularity_review', schema=copy.deepcopy(regularity.SCHEMA))
        if role == 'global':
            context['global_partner_evidence'] = partner_evidence(self.state)
            messages[1]['content'].append(image_message(self.state.directory / 'body_partner_review/views.jpg'))
        elif role == 'mm':
            context['global_partner_guidance'] = current_guidance(self.state)
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(context, ensure_ascii=False)))
        return messages

    def _body_dispatch(self, role, action, args):
        def exposed(state):
            return state.spec.get(POLICY) == policy_binding() or BASE_B_EXPOSED(state)
        def budget(state, stage=None, now=None, operation=None):
            if state is self.state and action == 'execute_known' and operation is None:
                operation = 'known'
            return check_budget(state, stage, now, operation)
        with LOCK, patch.object(resource_budget, 'check', budget), patch.object(task_card, 'b_exposed', exposed):
            return super().execute(role, action, args)

    def execute(self, role, action, args):
        state = self.state
        if state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen body-review policy changed')
        if role != state.role() or state.data['status'] != 'active':
            raise PermissionError('Only the scheduled active role can act')
        if 'task_card' in args or 'method_feedback' in args:
            return self._body_dispatch(role, action, args)
        if action == 'execute_stage' and args.get('operation') == 'work_package':
            import stage_work_package_v1
            return stage_work_package_v1.execute(self, role, args, self.execute)
        arguments = copy.deepcopy(args)
        stage = arguments.get('stage', (state.data.get('pending') or {}).get('stage'))
        body = None
        partner = None
        guidance = None
        if action == 'review_stage' and stage in BODY_STAGES:
            body = assessment(arguments.pop('body_assessment', None), stage,
                              all(arguments.get('verdicts', {}).values()),
                              regularity_required=stage == 'mm' and regularity.enabled(state))
        if action == 'approve_handoff' and stage in ('mm', 'solid'):
            body = assessment(arguments.pop('body_assessment', None), stage, arguments.get('accepted') is True,
                              regularity_required=stage == 'mm' and regularity.enabled(state))
            partner = partner_review(state, arguments.pop('partner_review', None))
        if 'b_guidance' in arguments:
            target = arguments.get('target') if action == 'rollback' else arguments.get('role') if action == 'consult_role' else 'mm'
            if role != 'global' or action not in ('rollback', 'resume_specialist', 'consult_role') or target != 'mm':
                raise PermissionError('Only global can direct explicit B guidance to MM')
            if action == 'resume_specialist' and state.next_stage() != 'mm':
                raise PermissionError('B guidance resumption must target MM')
            source = state.latest('mm')
            if not source or not source.get('artifact_hash') or source['status'] not in ('accepted', 'rejected', 'invalidated'):
                raise ValueError('Guidance requires an actual reviewed MM source')
            guidance = dict(partner_review(state, arguments.pop('b_guidance')),
                source_attempt=source['id'], source_hash=source['artifact_hash'], author='global',
                interpretation_is_not_GT=True, raw_B_forwarded=False)
        disposition = arguments.pop('repair_disposition', None)
        if disposition is not None and (action != 'pause_task' or role != 'global'):
            raise PermissionError('Repair disposition belongs to the existing global stop decision')
        option = repair_option(state)
        if action == 'pause_task' and role == 'global' and option:
            if not isinstance(disposition, dict) or set(disposition) != {'attempted', 'reason'} or type(disposition['attempted']) is not bool:
                raise ValueError('Before a geometric stop, explain attempted repair or the specific repair blocker')
            disposition = dict(attempted=disposition['attempted'], reason=compact_text(disposition['reason'], 'repair disposition'))
            current = state.latest(option['stage'])
            if disposition['attempted'] and not any(row['stage'] == option['stage']
                    and row.get('dependencies') == current.get('dependencies')
                    and row['operation'] in ('novel', 'known', 'geometry_prior')
                    for row in state.data['attempts']):
                raise ValueError('No executed geometric repair supports attempted=true')
        prior_guidance = current_guidance(state) if role == 'mm' and action == 'execute_stage' else None
        result = self._body_dispatch(role, action, arguments)
        if body is not None:
            attempt = state.latest(stage)
            if action == 'review_stage':
                attempt['body_assessment'] = body
                result['geometric_repair_option'] = repair_option(state)
            else:
                state.data.setdefault('body_handoff_reviews', []).append(dict(attempt=attempt['id'],
                    artifact_hash=attempt['artifact_hash'], assessment=body, partner_review=partner,
                    accepted=arguments['accepted']))
        if guidance is not None:
            state.data['global_partner_guidance'] = guidance
            result['B_informed_MM_guidance'] = True
        if prior_guidance and result.get('attempt'):
            state.latest('mm')['context_provenance'] = dict(B_informed=True, guidance_source=prior_guidance['source_attempt'],
                partner_token=prior_guidance['token'], raw_B_access=False, GT_used=False)
        if disposition is not None:
            state.data['body_repair_disposition'] = disposition
        if body is not None or guidance is not None or prior_guidance or disposition is not None:
            state.commit()
        return result


class Controller(BodyReviewMixin, ReliableController):
    pass


def initialize_body_review(initializer, *args, **kwargs):
    def fresh(*inner_args, **inner_kwargs):
        directory = Path(initializer(*inner_args, **inner_kwargs))
        state = read(directory / 'state.json')
        if (state.get('attempts') or state.get('transactions') or state.get('status') != 'active'
                or POLICY in read(directory / 'spec.json')):
            raise ValueError('New runs only; never upgrade old experiments')
        return directory
    directory = Path(initialize_reliability(fresh, *args, **kwargs))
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
