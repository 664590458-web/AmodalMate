import copy
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save, verify
from execution_reliability_v1 import LOCK
from body_partner_evidence_v1 import image_message
import stability_runtime_v1 as runtime


POLICY = 'mm_review_efficiency_v1'
FILES = ('mm_review_efficiency_v1.py', 'mm_review_geometry_v1.py', 'mm_review_worker_v1.py',
    'ops/mm_review_entry_v1.py', 'ops/continue_mm_review_v1.py', 'protocols/mm_review_efficiency_v1.md')
INSTRUCTIONS = '''Explicit user-authorized MM efficiency policy, still four-role v1. This overrides ONLY older MM
geometry-prior descriptions that require every numeric fit check to pass. Preserve the original white-canvas,
whole-occlusion replacement mechanism; do not introduce local overlays, B/GT access or automatic acceptance.
Executable/integrity eligibility is not geometric approval. All measured fit scores and failed checks remain
visible, but per-color IoU, global silhouette IoU, interior conflicts, relation residuals and support counts are
ADVISORY evidence for the existing MM/global body review. No individual quality score is an automatic veto.
Compare the actual corrected image against visible A: main faces/cross-section/silhouette must remain plausible,
continuous and suitable for reconstruction. Small shade bands and raster edge discrepancies can be recorded as
warnings when they do not alter the body. A main_shape_defect/unresolved BODY judgment must still be rejected;
never relabel a material structural contradiction as an unknown local detail to satisfy throughput.
Use the existing body_assessment and global partner_review, not an additional approval round. Numerical
eligibility alone cannot establish hidden shape, goal satisfaction or completion. Do not reject only because
a historical strict check is false, and do not describe a retained original as the proposed correction.
Prefer an existing reviewable candidate over another fitting script or expensive diffusion call when its body
is already reasonable. Inspect the actual candidate first; old strict-fit failures alone do not justify regeneration.
The bounded renderer now allows 1..64 primitives, 3..128 polygon vertices, finite nonzero edges (including
sub-2-pixel edges); actual zero-length/zero-area geometry, unobserved colors and malformed files remain errors.
For a retained proposal listed in mm_review_efficiency.candidates, MM may execute_stage(stage="mm",
operation="geometry_prior", parameters={"prior":"agent_geometry_v1","proposal_ref":"mm_NNN"}, plan=...).
Omit code, cite both the current MM and chosen proposal in plan.evidence_ids. This copies only the verified
agent-authored proposal, rerenders from the ORIGINAL MM source, and creates a fresh independent review;
it does not reuse a pass verdict or repeat diffusion. Old rejection records are unchanged.
For a new method write a self-contained /work/proposal.json script; /input/outputs and historical diagnostics
are NOT mounted there. Use explicit proposal_ref rather than guessing a nonexistent path.
After two unsuccessful new CPU proposals for the same source, use the EXISTING global escalation to choose
a retained candidate, a genuinely changed authorized regeneration, or mark this example unresolved and move
the serial batch onward. Do not keep changing shade polygons or wording. Global may grant ONE extra CPU
trial via resume_specialist with mm_retry_extension={reason:"new causal approach", evidence_ids:[current IDs]}.
The extension is not automatic and never resets total usage or generation limits. Proposal-reference reuse
is bounded to one evaluation per proposal content/source/policy, not a new progress credit for every read.
Execution failures must name the actual stderr and be reported as execution failure, not bad geometry.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', sources={name: digest(HERE / name) for name in FILES},
        instructions_sha256=object_hash(INSTRUCTIONS), numerical_quality_is_advisory=True,
        automatic_acceptance=False, mm_geometry_mode='legacy_occlusion_replacement', body_review_required=True)


def record_directory(directory):
    return HERE / 'reports' / Path(directory).name / POLICY


def verify_binding(directory):
    directory = Path(directory)
    binding = policy_binding()
    if read(directory / 'spec.json').get(POLICY) == binding:
        return binding
    record = read(record_directory(directory) / 'authorization.json')
    if (record.get('run') != str(directory.resolve()) or not record.get('user_authorization')
            or record.get('binding') != binding or record.get('spec_sha256') != digest(directory / 'spec.json')
            or record.get('release_sha256') != digest(directory / 'release.json')):
        raise ValueError('Explicit MM review policy authorization is missing or stale')
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen original source changed: ' + filename)
    return binding


def source_identity(attempt):
    source = attempt.get('geometry_prior_source') or attempt.get('receipt', {}).get('evidence', {}).get('source')
    return source.get('attempt') if source else attempt['id']


def proposal_identity(proposal):
    content = {key: proposal.get(key) for key in ('schema', 'primitives', 'constraints')}
    for key in ('evidence_edges', 'evidence_curves'):
        content[key] = [{name: value for name, value in row.items() if name != 'reason'} for row in proposal.get(key, [])]
    return object_hash(content)


def update_contracts(content):
    if isinstance(content, list):
        for value in content:
            update_contracts(value)
    elif isinstance(content, dict):
        for key, value in list(content.items()):
            if key == 'mm_geometry_reasoning_contract':
                from stability_mm_colors_v1 import capability_contract
                contract = capability_contract()
                contract.update(fixed_checks='Independent provenance/rendering and protected RGB remain hard. All numeric geometry-fit checks are advisory for MM/global body review.',
                    representation_limits='1..64 primitives, 3..128 polygon vertices; finite nonzero edges and area; bounded canvas and observed colors.',
                    stop='After two failed new CPU proposals coordinate through global; one evidence-backed extension; no automatic acceptance or unlimited retries.',
                    proposal_reuse='parameters.proposal_ref names a verified proposal from this original MM; omit code and cite current/selected attempts.')
                contract['schema']['primitives'][0]['vertices'] = '3..128 ordered [x,y] image-pixel vertices'
                contract['observed_palette'] = 'Top8 observed colors plus exact proposed RGB with >=20 observed pixels; per-color .95 fits are recorded advisory evidence, not automatic vetoes.'
                content[key] = contract
            else:
                update_contracts(value)


def candidates(backend, deduplicate=True):
    current = backend.state.latest('mm')
    if not current:
        return []
    source = source_identity(current)
    result, seen = [], set()
    for attempt in reversed(backend.state.data['attempts']):
        if (attempt['stage'] != 'mm' or attempt.get('operation') != 'geometry_prior'
                or source_identity(attempt) != source or attempt['status'] not in ('accepted', 'rejected', 'invalidated')):
            continue
        root = backend.root(attempt)
        relative = 'outputs/mm/geometry_prior/proposal.json'
        path = root / relative
        checksum = attempt.get('files', {}).get(relative)
        if (not checksum or not path.is_file() or path.is_symlink()
                or path.stat().st_size > 64000 or digest(path) != checksum):
            continue
        proposal = read(path)
        if proposal.get('schema') != 'visible_geometry_v1':
            continue
        prediction = attempt.get('receipt', {}).get('evidence', {}).get('independent_prediction', {})
        image_checksum = attempt.get('files', {}).get('outputs/mm/geometry_prior/proposed.png') if prediction.get('checks') else None
        identity = image_checksum or proposal_identity(proposal)
        if deduplicate and identity in seen:
            continue
        result.append(dict(attempt=attempt['id'], artifact_hash=attempt['artifact_hash'], proposal_sha256=checksum,
            source_attempt=source, historical_status=attempt['status'],
            candidate_rendered=bool(prediction.get('checks')), prediction=prediction))
        seen.add(identity)
    return result


def reuse_proposal(backend, arguments):
    arguments = copy.deepcopy(arguments)
    reference = arguments.get('parameters', {}).pop('proposal_ref', None)
    if reference is None:
        return arguments, None
    if arguments.get('code') or arguments.get('stage') != 'mm' or arguments.get('operation') != 'geometry_prior':
        raise ValueError('proposal_ref is an MM geometry-prior alternative to code, not an acceptance override')
    row = next((item for item in candidates(backend, deduplicate=False) if item['attempt'] == reference), None)
    if row is None:
        raise ValueError('Proposal is stale, unverified or belongs to a different original MM')
    required = {reference, backend.state.latest('mm')['id']}
    if not required.issubset(arguments.get('plan', {}).get('evidence_ids', [])):
        raise ValueError('Cite the current MM and selected proposal in plan.evidence_ids')
    attempt = next(item for item in backend.state.data['attempts'] if item['id'] == reference)
    verify(backend.root(attempt), attempt['files'])
    proposal = read(backend.root(attempt) / 'outputs/mm/geometry_prior/proposal.json')
    key = object_hash([source_identity(attempt), proposal_identity(proposal), POLICY])
    if key in backend.state.data.get(POLICY, {}).get('reused_proposals', []):
        raise ValueError('This exact proposal already received current-policy evaluation; review it instead of rerunning')
    arguments['code'] = ('import json\nfrom pathlib import Path\nretained_proposal = json.loads('
        + repr(json.dumps(proposal)) + ')\nPath("/work/proposal.json").write_text(json.dumps(retained_proposal))\n')
    if len(arguments['code'].encode()) > 24000:
        raise ValueError('Retained proposal exceeds the bounded self-contained writer size')
    return arguments, dict(key=key, source=reference, proposal_sha256=row['proposal_sha256'])


class BackendMixin:
    def run_worker(self, root, settings, name='worker'):
        if settings.get('stage') != 'mm':
            return super().run_worker(root, settings, name)
        binding = verify_binding(self.state.directory)
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if (isinstance(command, (list, tuple)) and len(command) > 3
                    and Path(command[2]).name in ('stability_runtime_worker_v1.py', 'legacy_runtime_worker_v1.py')):
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: binding, 'mm_review_delegate': Path(command[2]).name})
                save(job, payload)
                command[2] = str(HERE / 'mm_review_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class ReviewMixin:
    def __init__(self, directory):
        verify_binding(Path(directory))
        super().__init__(directory)
        self.backend.__class__ = type('MMReviewBackend', (BackendMixin, self.backend.__class__), {})

    def trial_count(self):
        current = self.state.latest('mm')
        if not current:
            return 0
        return sum(row['stage'] == 'mm' and row.get('mm_review_policy') == POLICY
            and not row.get('proposal_reuse') and source_identity(row) == source_identity(current)
            for row in self.state.data['attempts'])

    def trial_limit(self):
        return 2 + int(bool(self.state.data.get(POLICY, {}).get('retry_extension')))

    def escalate_mm(self):
        self.state.data['pending'] = dict(kind='escalation', source_role='mm', from_stage='mm', target_stage='mm',
            reason='Bounded MM repair window exhausted without an accepted body; repeated numerical/scripting trials are not progress.',
            suggested_action='Review retained proposals, grant at most one causally justified extra CPU trial, or stop this example unresolved and continue the batch.',
            evidence_ids=[self.state.latest('mm')['id']])
        self.state.commit()
        return dict(status='global_coordination_required', geometry_accepted=False, attempts=self.trial_count())

    def snapshot(self, role):
        verify_binding(self.state.directory)
        messages = copy.deepcopy(super().snapshot(role))
        for message in messages:
            for part in message.get('content', []) if isinstance(message.get('content'), list) else []:
                if part.get('type') != 'input_text':
                    continue
                try:
                    content = json.loads(part['text'])
                except (ValueError, TypeError):
                    continue
                update_contracts(content)
                part['text'] = json.dumps(content, ensure_ascii=False)
        messages[0]['content'] += '\n' + INSTRUCTIONS
        if role in ('mm', 'global'):
            rows = candidates(self.backend)
            rows.sort(key=lambda row: bool(row['prediction'].get('checks')), reverse=True)
            rows = rows[:3]
            messages[1]['content'].append(dict(type='input_text', text=json.dumps({POLICY: dict(
                candidates=rows, new_cpu_trials=self.trial_count(), trial_limit=self.trial_limit(),
                quality_checks_advisory=True, body_review_required=True)}, ensure_ascii=False)))
            for row in rows:
                attempt = next(item for item in self.state.data['attempts'] if item['id'] == row['attempt'])
                relative = 'outputs/mm/geometry_prior/proposed.png'
                path = self.backend.root(attempt) / relative
                if (row['candidate_rendered'] and path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 * 1024 * 1024
                        and attempt.get('files', {}).get(relative) == digest(path)):
                    messages[1]['content'].append(dict(type='input_text', text='Historical UNAPPROVED candidate '
                        + row['attempt'] + '; actual proposed pixels, not the retained original. Reuse requires fresh checks and body review.'))
                    messages[1]['content'].append(image_message(path))
        return messages

    def execute(self, role, action, args):
        verify_binding(self.state.directory)
        if role != self.state.role() or self.state.data['status'] != 'active':
            raise PermissionError('Only the scheduled active role can act')
        arguments = copy.deepcopy(args)
        extension = arguments.pop('mm_retry_extension', None)
        if extension is not None:
            known = {row['id'] for row in self.state.data['attempts'] + self.state.data.get('diagnostics', [])}
            if (role != 'global' or action != 'resume_specialist' or self.state.next_stage() != 'mm'
                    or self.state.data.get(POLICY, {}).get('retry_extension')
                    or not isinstance(extension, dict) or set(extension) != {'reason', 'evidence_ids'}
                    or not isinstance(extension['reason'], str) or not extension['reason'].strip()
                    or not isinstance(extension['evidence_ids'], list) or not extension['evidence_ids']
                    or not set(extension['evidence_ids']).issubset(known)):
                raise ValueError('One evidence-backed global MM retry extension is available via existing resume_specialist')
        is_prior = role == 'mm' and action == 'execute_stage' and arguments.get('stage') == 'mm' and arguments.get('operation') == 'geometry_prior'
        reuse = None
        if is_prior:
            arguments, reuse = reuse_proposal(self.backend, arguments)
            if reuse is None and self.trial_count() >= self.trial_limit():
                return self.escalate_mm()
        before = len(self.state.data['attempts'])
        generation = (action == 'execute_stage' and arguments.get('stage') in ('mm', 'trellis')
            and arguments.get('operation', 'default') == 'default')
        if generation:
            result = super(runtime.RuntimeMixin, self).execute(role, action, arguments)
        elif reuse:
            import knowledge.routing as routing
            original_retrieved = routing.retrieved_current
            def existing_proposal_read(state, owner):
                return (state is self.state and owner == 'mm') or original_retrieved(state, owner)
            with LOCK, patch.object(routing, 'retrieved_current', existing_proposal_read):
                result = super().execute(role, action, arguments)
        else:
            result = super().execute(role, action, arguments)
        if extension is not None:
            self.state.data.setdefault(POLICY, {})['retry_extension'] = extension
        if is_prior and len(self.state.data['attempts']) > before:
            attempt = self.state.latest('mm')
            attempt['mm_review_policy'] = POLICY
            if reuse:
                attempt['proposal_reuse'] = reuse
                self.state.data.setdefault(POLICY, {}).setdefault('reused_proposals', []).append(reuse['key'])
        if extension is not None or is_prior:
            self.state.commit()
        if (role == 'mm' and action == 'review_stage' and arguments.get('stage') == 'mm'
                and self.state.latest('mm')['status'] == 'rejected' and self.trial_count() >= self.trial_limit()):
            result = dict(result, efficiency_handoff=self.escalate_mm())
        return result


class Controller(ReviewMixin, runtime.Controller):
    pass


class ResidentController(ReviewMixin, runtime.ResidentController):
    pass


def legacy_controller(directory):
    from legacy_runtime_recovery_v1 import Controller as LegacyController
    class LegacyReviewController(ReviewMixin, LegacyController):
        pass
    return LegacyReviewController(directory)


def initialize_review(initializer, *args, **kwargs):
    directory = Path(runtime.initialize_runtime(initializer, *args, **kwargs))
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release['files'].update({str(HERE / name): digest(HERE / name) for name in FILES})
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
