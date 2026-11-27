import copy
import json
from pathlib import Path

from assembly_efficiency_v1 import Backend as EfficientBackend
from common import HERE, digest, manifest, object_hash, read, save, verify
from completion_uncertainty_v1 import Controller as UncertaintyController, initialize_uncertainty
from interface_access import b_available
from stage_workflow_v1 import State as WorkflowState
import authored_acceptance_contract_v1 as contract
import authored_acceptance_executor_v1 as executor


POLICY = 'authored_acceptance_v1'
FILES = ('authored_acceptance_contract_v1.py', 'authored_acceptance_executor_v1.py',
         'authored_acceptance_v1.py', 'run_authored_acceptance_v1.py',
         'ops/launch_authored_acceptance_v1.py', 'ops/confirmed_authored_acceptance_v1.py',
         'protocols/authored_acceptance_v1.md')
REPORT = 'inspection/authored_acceptance.json'
INSTRUCTIONS = '''Agent-authored assembly acceptance, still four-role v1:
For generic/new attachment relations, the assembly agent owns both the solver AND an executable geometric acceptance program. The goal is correct meaningful A/B connection, not merely low collision and surface contact, and not exact hidden-GT restoration. Identify the necessary interface relationships from current authorized A/B evidence (for example corresponding openings/axes when these enable the connection). Unknown noncritical details remain unknown. Do not silently replace an unmeasured required relation with a disclaimer and request complete. Reuse applicable own-role experience; otherwise write the missing measurements yourself. No main-session geometric solution or fixed hole-specific tool is supplied.
After accepted joint A/B candidates and any necessary approved repair, before assembly execution, register via execute_stage:{stage:"assembly",operation:"register_acceptance",parameters:{definition:<contract>,evidence_token:<current snapshot token>,change_reason:<required when changing a previous method>},code:<Python>}. This is registration, not an extra global approval, pose trial or new experimental evidence. New geometry, candidate selection, scale, diagnostics or method code requires re-registration on current evidence. The evidence_token also prevents a new binding from reusing an old action-cache result. Failed programs and failed controls need targeted correction, not weaker criteria. Method revisions and reasons are shown at the existing global review.
Definition fields: schema="agent_acceptance_v1", name (short lowercase id), goal, conditions, exclusions (each 12..1600 characters), requirements (1..8 items with id,description,unit,min,max), parameters (bounded JSON), counterexamples (1..8 items with id,reason,violates:[requirement ids],rotation:3x3 proper rotation,translation_mm:3-vector). Units: mm,degrees,mm2,mm3,dimensionless. Every requirement needs a targeted counterexample. Each counterexample moves A from the assembled pose by A_vertices @ rotation.T + translation_mm in B's coordinate frame, while B stays fixed. Choose wrong correspondence/tangential shifts/wrong rotation that test the missing connection, not only separated bodies. Supply realistic numerical tolerances for exported meshes upfront; normal float rounding is not substantive shape damage. Do not change the platform collision/contact thresholds, demand exact original proportions or restore material-budget gates.
Python (<=16000 bytes) reads /input/request.json, whose cases list {id,A,B} names of readonly .npz meshes with vertices and faces, already in common mm coordinates. It also supplies parameters and requirements:[{id,unit}], not expected labels or acceptance intervals. Cases are randomly named and shuffled; both meshes undergo a common random rigid frame change. Derive features from actual meshes, optionally using declared face-index seeds and geometric dimensions; do not key on absolute world positions, case order, filenames or guessed positive cases. Emit ONLY /work/measurements.json: {"measurements":[{"case_id":...,"values":{"requirement_id":{"value":finite_number,"A_faces":[actual triangle indices],"B_faces":[actual triangle indices]}}}]}. Every case and requirement is mandatory. No passed flag, thresholds, arbitrary paths, mesh edits, GT, credentials or network. Programs are executed in the existing restricted numeric sandbox.
The executor checks selected mesh AND reloaded GLB, runs targeted wrong-assembly controls and repeats in a different common rigid frame/order. It applies the frozen measurement intervals itself. Constant-pass, missing, nonfinite or unstable results fail. Existing independent collision, mesh, source, B-immutability and export checks still apply: custom checks only add conditions, never override failures. Measurements are agent-authored algorithms, NOT independent proof that all mechanical semantics are covered.
Assembly reviews the actual measurements and images using the existing target_fit rubric. Global uses the existing final approve_handoff, adding acceptance_review:{method_id,report_sha256,covered_requirements:[all ids],goal_coverage:true,reason:<specific explanation of why the observed A/B relationship is covered>,unresolved_critical:[]}. Judge the task and A/B evidence, not just the author's checklist; inspect the code/face support and counterexamples. If a necessary relation is missing or an unresolved functional connection remains, reject/rollback to assembly with a specific directive to implement it. No new approval round and no automatic complete. Noncritical uncertainty alone is not rejection.
Executed acceptance methods and case outcomes are saved in the existing assembly experience library, including failures. read_method exposes the saved definition and code only to authorized assembly, as an adaptation example. Re-derive all current feature parameters, register, execute and review again; historical pass is not current pass and execute_known cannot bypass this chain. Built-in typed checks retain their existing route; this extension enforces agent-authored acceptance for generic relation candidates, not MM/TRELLIS stages. Never forward B-informed acceptance code or measurements to upstream roles.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        generic_acceptance_required=True, self_reported_pass_allowed=False, new_approval_round=False)


CONTINUITY = 'accepted_execution_continuity_v1'
REVIEW_ONLY_SOURCES = ('runtime.py', 'state.py', 'original_assembly_v1.py', 'technical_diagnostics_v1.py',
    'workflow_actions_v1.py', 'workflow_runtime_v1.py', 'review_efficiency_v1.py', 'interface_access.py',
    'authored_acceptance_v1.py')


def validate_accepted_basis(state, attempt, record, current=None):
    if state.data.get('current', {}).get('assembly') != attempt['id']:
        raise ValueError('Accepted execution must belong to the current assembly artifact')
    current = contract.basis(state) if current is None else current
    previous = record['basis']
    if (set(previous) != set(current) or any(previous[key] != current[key]
            for key in previous if key not in ('diagnostics', 'frozen_code'))):
        raise ValueError('Accepted assembly execution inputs changed; new execution checks are required')
    if any(row not in current['diagnostics'] for row in previous['diagnostics']):
        raise ValueError('Previously evaluated diagnostic evidence is missing or changed')
    if previous['frozen_code'] == current['frozen_code']:
        return dict(status='verified_original_execution', supplemental_diagnostics=True, source_migration=False)
    binding = state.data.get('workflow', {}).get(CONTINUITY, {}).get(attempt['id'])
    path = state.directory / 'workflow' / (CONTINUITY + '_' + attempt['id'] + '.json')
    if (not binding or path.is_symlink() or path.parent.is_symlink() or not path.is_file()
            or digest(path) != binding.get('sha256')):
        raise ValueError('Accepted execution requires a verified review-only source continuity receipt')
    receipt = read(path)
    expected = dict(attempt=attempt['id'], artifact_hash=attempt['artifact_hash'],
        method_id=record['id'], method_version=record['method_version'],
        report_sha256=attempt['receipt']['authored_acceptance']['report_sha256'],
        current_spec_hash=object_hash(state.spec))
    if receipt.get('version') != CONTINUITY or any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Accepted execution continuity identity or specification changed')
    before, after = receipt.get('before_sources'), receipt.get('after_sources')
    if (not isinstance(before, dict) or not isinstance(after, dict)
            or object_hash(before) != previous['frozen_code'] or object_hash(after) != current['frozen_code']
            or after != read(state.directory / 'release.json')['files']):
        raise ValueError('Accepted execution source manifests do not match the original report and current release')
    changed = {name for name in set(before) | set(after) if before.get(name) != after.get(name)}
    allowed = {str(HERE / name) for name in REVIEW_ONLY_SOURCES}
    if (not changed or not changed.issubset(allowed) or sorted(changed) != receipt.get('changed_sources')
            or any(name not in before or name not in after or digest(name) != after[name] for name in changed)):
        raise ValueError('Unverified or non-review source changes cannot reuse accepted execution')
    return dict(status='verified_original_execution', supplemental_diagnostics=True, source_migration=True,
        receipt_sha256=binding['sha256'], automatic_acceptance=False)


def validate_current(state, attempt):
    accepted = attempt.get('status') == 'accepted'
    record, definition, code = contract.method(state, current=not accepted)
    if attempt.get('acceptance_method_id') != record['id']:
        raise ValueError('Assembly was not evaluated with the currently registered acceptance method')
    if accepted:
        validate_accepted_basis(state, attempt, record)
    root = contract.root_for(state, attempt)
    verify(root, attempt['files'])
    path = root / REPORT
    receipt = attempt['receipt'].get('authored_acceptance', {})
    if (path.is_symlink() or not path.is_file() or attempt['files'].get(REPORT) != digest(path)
            or receipt.get('report_sha256') != digest(path)):
        raise ValueError('Current independently executed acceptance report is required')
    report = read(path)
    if (report.get('method_id') != record['id'] or report.get('method_version') != record['method_version']
            or report.get('basis') != record['basis'] or report.get('passed') is not True
            or report.get('base_hard_pass') is not True
            or report.get('output_binding') != executor.output_binding(root)):
        raise ValueError('Missing, failed or stale authored acceptance; current results cannot be approved')
    return record, definition, report


class State(WorkflowState):
    def review(self, role, stage, token, verdicts, reason, symptoms, **kwargs):
        attempt = self.latest(stage)
        if stage == 'assembly' and contract.required(self) and attempt['receipt']['hard_pass'] and all(verdicts.values()):
            validate_current(self, attempt)
        return super().review(role, stage, token, verdicts, reason, symptoms, **kwargs)

    def approve_handoff(self, role, accepted, reason, version_choice=None, acceptance_review=None):
        pending = self.data['pending'] or {}
        if pending.get('stage') == 'assembly' and contract.required(self) and accepted:
            if role != 'global' or pending.get('kind') != 'handoff':
                raise PermissionError('Only the existing global assembly handoff can confirm goal coverage')
            attempt = self.latest('assembly')
            record, definition, report = validate_current(self, attempt)
            fields = {'method_id', 'report_sha256', 'covered_requirements', 'goal_coverage', 'reason', 'unresolved_critical'}
            if not isinstance(acceptance_review, dict) or set(acceptance_review) != fields:
                raise ValueError('Global must explicitly review required connection coverage, not static contact alone')
            expected = [row['id'] for row in definition['requirements']]
            covered = acceptance_review['covered_requirements']
            if (acceptance_review['method_id'] != record['id']
                    or acceptance_review['report_sha256'] != digest(contract.root_for(self, attempt) / REPORT)
                    or not isinstance(covered, list) or sorted(covered) != sorted(expected)
                    or acceptance_review['goal_coverage'] is not True
                    or acceptance_review['unresolved_critical'] != []):
                raise ValueError('Unresolved or uncovered required connection prevents complete; route to assembly')
            contract.text(acceptance_review['reason'])
            attempt['acceptance_goal_review'] = copy.deepcopy(acceptance_review)
            self.commit()
        elif acceptance_review is not None:
            raise ValueError('Acceptance coverage belongs to an accepting generic assembly handoff')
        result = super().approve_handoff(role, accepted, reason, version_choice)
        if acceptance_review is not None:
            self.data['events'][-1]['acceptance_review'] = copy.deepcopy(acceptance_review)
            self.commit()
        return result


class Backend(EfficientBackend):
    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        if operation == 'register_acceptance':
            self.state.authorize(role, stage)
            if (role != 'assembly' or stage != 'assembly' or not b_available(self.state, role)
                    or not contract.required(self.state) or self.state.data.get('consultation')):
                raise PermissionError('Acceptance registration belongs to active generic assembly with authorized A/B')
            if self.state.latest('assembly') and self.state.latest('assembly')['status'] == 'awaiting_review':
                raise ValueError('Review the previous assembly before revising its acceptance method')
            if method or reuse_diagnostics or plan or not isinstance(parameters, dict) or set(parameters) - {'definition', 'change_reason', 'evidence_token'}:
                raise ValueError('Register with definition/code and optional change_reason only')
            if parameters.get('evidence_token') != object_hash(contract.basis(self.state)):
                raise ValueError('Registration requires the current snapshot evidence_token')
            return contract.register(self.state, parameters.get('definition'), code, parameters.get('change_reason'))
        needs_acceptance = stage == 'assembly' and contract.required(self.state)
        if needs_acceptance:
            self.state.authorize(role, stage)
            record, definition, program = contract.method(self.state)
        result = super().execute(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        if not needs_acceptance or not result.get('attempt'):
            return result
        attempt = self.state.latest('assembly')
        root = self.root(attempt)
        attempt['acceptance_method_id'] = record['id']
        receipt = copy.deepcopy(attempt['receipt'])
        receipt.pop('artifact_hash', None)
        if operation == 'reinspect':
            from technical_diagnostics_v1 import reuse_base_validation
            reused = reuse_base_validation(self.state, attempt, root)
            if reused:
                receipt['checks'].pop('authored_acceptance_passed', None)
                receipt['checks']['validated_assembly'] = True
                receipt['hard_pass'] = all(receipt['checks'].values())
                receipt.setdefault('evidence', {})['frozen_base_validation_reused_from'] = reused
        baseline = receipt['hard_pass'] is True
        report = dict(method_id=record['id'], method_version=record['method_version'], basis=record['basis'],
            base_hard_pass=baseline, passed=False, executed=False)
        try:
            contract.method(self.state, record['id'])
            if baseline:
                report.update(executor.run(root, record, definition, program, root / 'authored_acceptance'))
                report['executed'] = True
            else:
                report['reason'] = 'Existing independent assembly checks failed; authored checks cannot override them'
        except Exception as error:
            report.update(passed=False, reason=str(error)[:1800], error_type=type(error).__name__)
        passed = baseline and report['passed'] is True
        import assembly_objective_v1 as objective
        objective_record = self.state.spec.get(objective.KEY)
        objective.annotate(report, objective_record)
        results_path = root / 'outputs/stage_assembly/results.json'
        if results_path.is_file():
            results = read(results_path)
            results.update(base_static_pass=results.get('passed'), passed=passed,
                authored_acceptance=dict(method_id=record['id'], passed=passed),
                acceptance_level='agent_measured_relations_pending_goal_review' if passed else 'failed')
            objective.annotate(results, objective_record)
            save(results_path, results)
            if report.get('executed'):
                report['output_binding'] = executor.output_binding(root)
        save(root / REPORT, report)
        receipt['hard_pass'] = passed
        receipt.setdefault('checks', {})['authored_acceptance_passed'] = passed
        receipt['authored_acceptance'] = dict(method_id=record['id'], method_version=record['method_version'],
            report_sha256=digest(root / REPORT), passed=passed, base_hard_pass=baseline,
            current_and_exported_pass=report.get('current_and_exported_pass'),
            targeted_controls=report.get('targeted_controls'), reason=report.get('reason'),
            deterministic_and_frame_invariant=report.get('deterministic_and_frame_invariant'),
            technical_failure_kind=('acceptance_program_error' if baseline and report.get('error_type')
                else 'measurement_repeatability' if baseline and report.get('current_and_exported_pass')
                and report.get('deterministic_and_frame_invariant') is False
                and report.get('targeted_controls') and all(report['targeted_controls'].values()) else None))
        receipt.setdefault('evidence', {}).update(passed=passed,
            authored_acceptance=dict(method_id=record['id'], passed=passed),
            acceptance_level='agent_measured_relations_pending_goal_review' if passed else 'failed')
        if objective_record and objective.is_demo(objective_record):
            receipt.update(assembly_objective=objective.DEMO, precise_fit_certified=False)
            objective.annotate(receipt['evidence'], objective_record)
        save(root / 'inspection/receipt.json', receipt)
        self.state.produced(attempt, receipt, manifest(root))
        return dict(result, hard_pass=passed, authored_acceptance=receipt['authored_acceptance'])


def remember_attempt(controller, attempt):
    if attempt.get('acceptance_experience') or not attempt.get('acceptance_method_id'):
        return
    state = controller.state
    record, definition, code = contract.method(state, attempt['acceptance_method_id'], current=False)
    root = contract.root_for(state, attempt)
    verify(root, attempt['files'])
    report = read(root / REPORT)
    if not report.get('base_hard_pass'):
        return
    entry = dict(owner='assembly', stages=['assembly'], description='Agent-authored acceptance: ' + definition['goal'],
        conditions=definition['conditions'], exclusions=definition['exclusions'], record_kind='diagnostic',
        tags=['authored_acceptance', 'connection_validation', definition['name']],
        attachment_type=state.spec['attachment_type'],
        procedure=contract.MEMORY_PREFIX + json.dumps(definition, ensure_ascii=False, allow_nan=False))
    evidence = dict(run=str(state.directory), attempt=attempt['id'], references=[attempt['id']],
        scope=object_hash(record['basis']), acceptance_schema=contract.SCHEMA,
        method_id=record['id'], method_version=record['method_version'], report_sha256=digest(root / REPORT),
        hard_pass=bool(report['passed'] and attempt['status'] == 'accepted'),
        measurements_passed=report['passed'], review_status=attempt['status'],
        review=copy.deepcopy(attempt.get('review')), goal_coverage_not_yet_certified=True,
        limitation='Only this recorded geometry and declared relations; not general mechanical or GT recovery.')
    memory = controller.memory('assembly')
    saved = memory.remember(entry, evidence, code)
    experience = dict(owner='assembly', id=saved['id'], evidence_ids=[attempt['id']],
        case_ids=[saved['evidence_case_id']] if saved.get('evidence_case_id') else None,
        execution_backed=evidence['hard_pass'], authored_acceptance=True)
    if evidence['hard_pass']:
        memory.certify(saved['id'], [attempt['receipt']], case_ids=experience['case_ids'])
    state.data['experiences'].append(experience)
    attempt['acceptance_experience'] = saved['id']
    state.commit()


class Controller(UncertaintyController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Agent-authored acceptance must be explicitly frozen in a new v1 run')
        super().__init__(directory)
        self.state = State(Path(directory))
        self.backend = Backend(self.state)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen authored acceptance policy changed')
        messages = copy.deepcopy(super().snapshot(role))
        if role not in ('assembly', 'global'):
            return messages
        messages[0]['content'] += '\n' + INSTRUCTIONS
        body = dict(policy=POLICY, required_for_generic_relations=contract.required(self.state), registered=None)
        store = self.state.data.get('authored_acceptance', {})
        current_basis = None
        authorized = b_available(self.state, 'assembly') or (role == 'global'
            and self.state.data['handoffs'].get('trellis') and self.state.latest('candidates')
            and self.state.latest('candidates')['status'] == 'accepted')
        if authorized:
            try:
                current_basis = contract.basis(self.state)
                body['evidence_token'] = object_hash(current_basis)
            except ValueError as error:
                body['evidence_token'] = None
                body['registration_blocker'] = str(error)
        if 'workflow_convergence_v1' in self.state.spec:
            stage = self.state.next_stage()
            body['registration_stage'] = 'assembly'
            body['registration_available'] = stage == 'assembly' and bool(body.get('evidence_token'))
            if stage != 'assembly':
                body['registration_status'] = 'not_yet_required'
                body['next_step'] = ('First execute and review supported joint candidates, then any approved repair. '
                    'At assembly the controller issues the token automatically from current accepted evidence. '
                    'Do not request a token from global or block candidate selection on an absent token.')
            elif not body['registration_available']:
                body['registration_status'] = 'blocked_by_current_evidence'
        if store.get('active') and authorized:
            record, definition, code = contract.method(self.state, current=False)
            body['registered'] = dict(id=record['id'], definition=definition, code=code,
                change_reason=record['change_reason'], previous=record['previous'],
                current_binding=record['basis'] == current_basis)
            if record['previous']:
                prior, prior_definition, unused = contract.method(self.state, record['previous'], current=False)
                body['registered']['previous_requirements'] = prior_definition['requirements']
            attempt = self.state.latest('assembly')
            if attempt and attempt.get('acceptance_method_id'):
                root = contract.root_for(self.state, attempt)
                verify(root, attempt['files'])
                report = read(root / REPORT)
                body['evaluation'] = {key: value for key, value in report.items()
                    if key not in ('basis', 'output_binding', 'repeat_measurements')}
                body['evaluation']['report_sha256'] = digest(root / REPORT)
                if attempt.get('status') == 'accepted' and attempt.get('acceptance_method_id') == record['id']:
                    try:
                        body['accepted_execution_binding'] = validate_accepted_basis(self.state, attempt, record, current_basis)
                        body.update(registration_available=False, registration_status='retained_original_execution',
                            next_step='Use this original executed method_id and report_sha256 for final goal review. '
                            'Supplemental read-only evidence does not require re-registration or repeated assembly. '
                            'Global must still assess all required relations and unresolved critical issues.')
                    except ValueError as error:
                        body['accepted_execution_binding'] = dict(status='blocked', reason=str(error))
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(dict(authored_acceptance=body),
            ensure_ascii=False, allow_nan=False)))
        return messages

    def execute(self, role, action, args):
        if action == 'execute_stage' and args.get('operation') == 'work_package':
            import stage_work_package_v1
            return stage_work_package_v1.execute(self, role, args, self.execute)
        entry = None
        if action == 'read_method':
            entry = self.memory(role).lookup(args.get('ref', args.get('id')))
            if str(entry.get('procedure', '')).startswith(contract.MEMORY_PREFIX):
                if role != 'assembly' or not b_available(self.state, role):
                    raise PermissionError('B-informed acceptance examples require authorized downstream assembly')
        result = super().execute(role, action, args)
        if entry and str(entry.get('procedure', '')).startswith(contract.MEMORY_PREFIX):
            memory = self.memory(role)
            library = memory.structured()
            path = library.path(entry['program_relative']) if library else Path(entry['code_path'])
            code = path.read_text()
            if path.is_symlink() or digest(path) != entry['code_sha256'] or (library and object_hash(code) != entry['program_hash']):
                raise ValueError('Archived acceptance program changed')
            result.pop('code_withheld', None)
            result.update(code=code, acceptance_definition=contract.definition(json.loads(entry['procedure'][len(contract.MEMORY_PREFIX):])),
                code_usage='Adaptation example only. Re-derive current face selections/parameters, register and execute on current A/B. No direct execute_known or inherited pass.')
        if action == 'review_stage' and args.get('stage') == 'assembly':
            attempt = self.state.latest('assembly')
            remember_attempt(self, attempt)
            result['acceptance_experience'] = attempt.get('acceptance_experience')
        return result


def initialize_authored(initializer, *args, **kwargs):
    directory = initialize_uncertainty(initializer, *args, **kwargs)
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
