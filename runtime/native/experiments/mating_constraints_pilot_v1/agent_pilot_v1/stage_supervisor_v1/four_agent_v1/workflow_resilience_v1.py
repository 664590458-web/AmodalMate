from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, OWNERS, digest, object_hash, read, save
from execution_reliability_v1 import LOCK
import mm_review_efficiency_v1 as review
import legacy_runtime_recovery_v1 as legacy
import resume_after_mm_fix_v1 as previous_recovery
import stability_reliability_v1 as stability
import diagnostic_delivery_v1 as media
from resumable_storage_v1 import compact_copies


POLICY = 'workflow_resilience_v1'
FILES = ('workflow_resilience_v1.py', 'workflow_resilience_worker_v1.py', 'diagnostic_delivery_v1.py',
    'resumable_storage_v1.py', 'ops/workflow_resilience_entry_v1.py', 'ops/continue_workflow_resilience_v1.py')
INSTRUCTIONS = '''Workflow resilience, still four-role v1, without weaker shape or assembly acceptance:
Diagnostic scripts should put image paths in diagnosis.json media:["/work/view.png"]. Legacy images:[...] is also
supported. The diagnostic_media_delivery receipt states which actual image pixels were attached. A path alone
is not a viewed image. Missing/corrupt/unauthorized media is an execution/evidence-delivery problem, not evidence
of bad shape. Do not regenerate geometry to repair missing attachments. Global may view explicitly cited current
A-only MM/TRELLIS diagnostic images; B-informed files remain unavailable to MM/TRELLIS, and hidden GT stays forbidden.
Use at most three fresh diagnostic executions on an unchanged current geometry before the existing global
coordination step. Reading/rewording diagnostics does not reset this window. Global can optionally add
diagnostic_extension:{question:"specific unresolved discriminating measurement",evidence_ids:[current ids]}
to resume_specialist once, allowing TWO additional diagnostic executions on that same geometry. Otherwise use
the actual existing evidence to execute/review a candidate, or report the specific unresolved capability.
This is not a demand to approve a bad mesh or to stop merely because a quantitative detail is imperfect.
For regular geometry distinguish SUPPORTED BODY STRUCTURE from UNKNOWN DIMENSIONS. A visible open channel must
not become a closed slab, but a trial does not require proving hidden GT wall thickness before it can be executed.
Where visible contour, material continuity and current MM support a structural hypothesis, the specialist may
execute a bounded parametric mesh candidate, declaring uncertain wall thickness/depth/interface dimensions as
assumptions rather than measured truth. Preserve supported main faces/overall object identity and compare before/
after in registered views. Retain the original as a comparison, never silently replace it. No unsupported whole-
body primitive replacement or metric-only acceptance. Use ordinary execute_stage(stage=current TRELLIS-owned
mesh stage,operation="novel",code=...,plan=...) and /work/repaired.npz; CPU repair is not GPU regeneration.
Optionally attach geometry_hypothesis:{supported_structure:"...",uncertain_dimensions:["parameter and assumption"],
preservation:"...",evidence_ids:[current ids]} to that existing execute_stage or global resume_specialist. This
records the hypothesis, not approval. Agent owns all numeric choices, code and geometric decisions. Global does
not write geometry. A physical trial still undergoes original independent checks and actual body review.
Unknown exact dimensions alone are not main-body uncertainty when shape/topology is supported: explain this
distinction in body_assessment. If topology itself is unresolved, do not accept it. Assembly later fits supported
A interfaces against actual B under the existing approvals; upstream agents do not receive raw B/GT/GT poses.
An authored acceptance script exception has no geometric pass/fail verdict. First inspect its real stderr and
input/coordinate assumptions, using existing calibration/negative-control evidence, before requesting another
mesh/pose edit. Fix the program when justified, never change a threshold simply to pass. A returned measured
collision/body failure is still a genuine failure. All old hashes, role boundaries and final global checks remain.
Settled diagnostic input/workspace COPIES are removed after use, while their programs, results, images and bound
trial artifacts remain. Read current methods and /input/trials/<id>, not a removed diagnostic workspace input.
Pauses remain resumable; successful final delivery retains key models/images and uses normal terminal compaction.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', parent_review=review.policy_binding(),
        recovery=previous_recovery.binding(), sources={name: digest(HERE / name) for name in FILES},
        instructions_sha256=object_hash(INSTRUCTIONS), geometry_thresholds_changed=False,
        body_review_required=True, automatic_acceptance=False)


def record_directory(directory):
    return HERE / 'reports' / Path(directory).name / POLICY


def verify_binding(directory):
    directory = Path(directory)
    binding = policy_binding()
    if read(directory / 'spec.json').get(POLICY) == binding:
        return binding
    record = read(record_directory(directory) / 'authorization.json')
    if (record.get('binding') != binding or record.get('run') != str(directory.resolve())
            or not record.get('user_authorization') or record['spec_sha256'] != digest(directory / 'spec.json')
            or record['release_sha256'] != digest(directory / 'release.json')):
        raise ValueError('Explicit resilience authorization changed')
    for filename, checksum in record['base'].get('controls', {}).items():
        if digest(filename) != checksum:
            raise ValueError('Previous authorization or activation changed: ' + filename)
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen original source changed: ' + filename)
    return binding


def activation(directory):
    verify_binding(directory)
    authorization = read(record_directory(directory) / 'authorization.json')
    active = read(record_directory(directory) / 'activation.json')
    expected = previous_recovery.limits_for(authorization, active['baseline_usage'],
        active['activated_at'], active['original_started_at'])
    if (active['authorization_sha256'] != digest(record_directory(directory) / 'authorization.json')
            or expected != active['effective_limits']):
        raise ValueError('Resilience activation allowance changed')
    return active


def install(controller):
    verify_binding(controller.state.directory)
    if not isinstance(controller, ResilienceMixin):
        controller.__class__ = type('ResilienceContinuation', (ResilienceMixin, controller.__class__), {})
    controller.backend.__class__ = type('ResilienceBackend', (BackendMixin, controller.backend.__class__), {})
    return controller


def acceptance_execution_failure(attempt):
    receipt = (attempt or {}).get('receipt', {})
    evidence = receipt.get('evidence', {})
    reason = evidence.get('reason', '')
    if ((attempt or {}).get('stage') == 'assembly' and receipt.get('checks', {}).get('worker_completed') is False
            and isinstance(reason, str) and 'Acceptance execution failed' in reason):
        return dict(attempt=attempt['id'], kind='acceptance_program_execution_failed',
            geometry_verdict='not_established', error=reason[-1800:],
            next_action='Check acceptance code and coordinate assumptions before another geometry edit; retain original thresholds')
    return None


class BackendMixin:
    def run_worker(self, root, settings, name='worker'):
        if POLICY in read(self.state.directory / 'spec.json'):
            return super().run_worker(root, settings, name)
        active = activation(self.state.directory)
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if (isinstance(command, (list, tuple)) and len(command) > 3
                    and Path(command[2]).name in previous_recovery.WORKERS):
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: policy_binding(), 'resilience_delegate': Path(command[2]).name,
                    'resilience_activation_sha256': digest(record_directory(self.state.directory) / 'activation.json')})
                if self.state.spec['resource_limits'] != active['effective_limits']:
                    raise ValueError('Controller/worker allowances disagree')
                save(job, payload)
                command[2] = str(HERE / 'workflow_resilience_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class ResilienceMixin:
    def __init__(self, directory):
        verify_binding(Path(directory))
        super().__init__(directory)
        self.backend.__class__ = type('ResilienceBackend', (BackendMixin, self.backend.__class__), {})

    def diagnostic_window(self):
        pending = self.state.data.get('pending') or {}
        stage = pending.get('from_stage') if pending.get('kind') == 'diagnostic_progress_review' else self.state.next_stage()
        identity = object_hash([stage, self.state.data['current']])
        windows = self.state.data.setdefault(POLICY, {}).setdefault('diagnostic_windows', {})
        return identity, windows.setdefault(identity, dict(count=0, extension=None, stage=stage))

    def hypothesis(self, value, role):
        if (role not in ('trellis', 'assembly', 'global') or not isinstance(value, dict)
                or set(value) != {'supported_structure', 'uncertain_dimensions', 'preservation', 'evidence_ids'}):
            raise ValueError('Use a supported-structure hypothesis with explicit uncertainty and evidence')
        for key in ('supported_structure', 'preservation'):
            if not isinstance(value[key], str) or not 20 <= len(value[key]) <= 1600:
                raise ValueError('Hypothesis requires specific structure and preservation reasoning')
        if (not isinstance(value['uncertain_dimensions'], list) or len(value['uncertain_dimensions']) > 6
                or any(not isinstance(item, str) or not 1 <= len(item) <= 600 for item in value['uncertain_dimensions'])):
            raise ValueError('At most six explicit dimensional assumptions')
        current = set(self.state.data['current'].values())
        current |= {row['id'] for row in self.state.data['diagnostics'] if row['scope'] == self.state.scope()
            and (row['owner'] == role or role == 'global')}
        if not isinstance(value['evidence_ids'], list) or not value['evidence_ids'] or not set(value['evidence_ids']) <= current:
            raise ValueError('Hypothesis must cite current evidence, not GT or stale artifacts')
        return copy.deepcopy(value)

    def snapshot(self, role):
        verify_binding(self.state.directory)
        with LOCK, patch.object(stability, 'append_images', media.append_images):
            messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        identity, window = self.diagnostic_window()
        unified = 'workflow_convergence_v1' in self.state.spec
        context = dict(diagnostic_window=dict(window, limit=None if unified else 3 + 2 * bool(window['extension']),
            policy='soft_progress_coordination' if unified else 'legacy_bounded_window'))
        if unified:
            context['diagnostic_window'].update(count=self.state.data.get('diagnostics_since_review', 0),
                coordinate_after_fresh_diagnostics=8, preparations_and_technical_failures_excluded=True)
        if role in ('assembly', 'global'):
            failure = acceptance_execution_failure(self.state.latest('assembly'))
            if failure:
                context['execution_failure'] = failure
        hypothesis = self.state.data.get(POLICY, {}).get('hypothesis')
        if hypothesis and hypothesis['scope'] == self.state.scope() and role in ('global', hypothesis['recipient']):
            context['geometry_hypothesis'] = hypothesis
        messages[1]['content'].append(dict(type='input_text', text=json.dumps({POLICY: context}, ensure_ascii=False)))
        return messages

    def execute(self, role, action, args):
        verify_binding(self.state.directory)
        args = copy.deepcopy(args)
        unified = 'workflow_convergence_v1' in self.state.spec
        identity, window = self.diagnostic_window()
        if 'diagnostic_extension' in args:
            value = args.pop('diagnostic_extension')
            current = set(self.state.data['current'].values()) | {row['id'] for row in self.state.data['diagnostics']
                if row['scope'] == self.state.scope()}
            if (role != 'global' or action != 'resume_specialist' or window['extension'] and not unified
                    or not isinstance(value, dict) or set(value) != {'question', 'evidence_ids'}
                    or not isinstance(value['question'], str) or not 20 <= len(value['question']) <= 1000
                    or not isinstance(value['evidence_ids'], list) or not value['evidence_ids']
                    or not set(value['evidence_ids']) <= current):
                raise ValueError('One explicit current-evidence diagnostic extension per unchanged geometry')
        else:
            value = None
        if not unified and action in ('diagnose', 'inspect_b') and not self.state.data.get('consultation') and window['count'] >= 3 + 2 * bool(window['extension']):
            if role != self.state.role() or role == 'global':
                raise PermissionError('Only the active specialist may request its diagnostic window')
            self.state.data['pending'] = dict(kind='diagnostic_progress_review', source_role=role,
                from_stage=window['stage'], target_stage=window['stage'],
                reason='Bounded diagnostic window reached; execute a supported hypothesis, extend one discriminating measurement, or record an unresolved capability.',
                evidence_ids=[row['id'] for row in self.state.data['diagnostics'][-3:]])
            self.state.commit()
            return dict(status='global_coordination_required', new_evidence=False, new_information=False)
        hypothesis = None
        if 'geometry_hypothesis' in args:
            if not (role == 'global' and action == 'resume_specialist' or role in ('trellis', 'assembly')
                    and action == 'execute_stage' and args.get('operation') == 'novel' and OWNERS.get(args.get('stage')) == role):
                raise ValueError('Attach hypothesis only to the existing supported execution or resumption action')
            hypothesis = self.hypothesis(args.pop('geometry_hypothesis'), role)
        before = len(self.state.data['diagnostics'])
        transactions = {row['id']: row for row in self.state.data.get('transactions', [])}
        try:
            if 'deferred_validation' in args:
                with self._reference_scope():
                    result = super().execute(role, action, args)
            else:
                result = super().execute(role, action, args)
        except Exception:
            for index, row in enumerate(self.state.data.get('transactions', [])):
                original = transactions.get(row['id'])
                if original is not None and original is not row:
                    original.clear()
                    original.update(row)
                    self.state.data['transactions'][index] = original
            self.state.commit()
            raise
        if value is not None:
            window['extension'] = value
        new_diagnostics = self.state.data['diagnostics'][before:]
        window['count'] += (sum(row.get('status') == 'completed' and not row.get('dependency_reuse_of')
            for row in new_diagnostics) if unified else len(new_diagnostics))
        if hypothesis:
            recipient = self.state.role() if role == 'global' else role
            record = dict(proposal=hypothesis, scope=self.state.scope(), recipient=recipient,
                status='hypothesis_not_acceptance', automatic_acceptance=False)
            self.state.data.setdefault(POLICY, {})['hypothesis'] = record
            if action == 'execute_stage' and self.state.latest(args['stage']):
                self.state.latest(args['stage'])['geometry_hypothesis'] = record
        self.state.commit()
        if new_diagnostics:
            compact_copies(self.state, identities={row['id'] for row in new_diagnostics})
        if action == 'execute_stage' and args.get('stage') == 'assembly':
            failure = acceptance_execution_failure(self.state.latest('assembly'))
            if failure:
                result['execution_classification'] = failure
        return result

    def live(self):
        try:
            with previous_recovery.decision_scope():
                return super().live()
        except previous_recovery.transport.RequestUnavailable:
            if self.state.data['status'] != 'paused_external_service' or not previous_recovery.safely_failed_request(self.state):
                raise
            return self.state.data['status']
        except previous_recovery.transport.RequestBudgetExceeded:
            if self.state.data['status'] != 'paused_resource_budget':
                raise
            return self.state.data['status']
        finally:
            compact_copies(self.state)


class Controller(ResilienceMixin, review.Controller):
    pass


class ResidentController(ResilienceMixin, review.ResidentController):
    pass


def initialize_review(initializer, *args, **kwargs):
    directory = Path(review.initialize_review(initializer, *args, **kwargs))
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('attempts') or state.get('transactions') or POLICY in spec:
        raise ValueError('Only initialize a new run with resilience; old runs require explicit authorization')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
