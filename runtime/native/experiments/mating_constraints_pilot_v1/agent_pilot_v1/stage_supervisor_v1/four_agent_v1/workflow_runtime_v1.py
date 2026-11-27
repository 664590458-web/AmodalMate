from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import copy
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save
import fresh_evidence_runtime_v1 as fresh
import compact_memory_runtime_v1 as memory
import workflow_acceptance_v1 as acceptance
import workflow_actions_v1 as actions
import workflow_bundles_v1 as bundles
import workflow_context_v1 as context
import workflow_evidence_v1 as evidence
import workflow_metrics_v1 as metrics
import workflow_policy_v1 as policy
import workflow_recovery_v1 as recovery
import workflow_diagnostics_v1 as diagnostics
import resident_pool_v1 as resident_pool
import serial_resident_v1 as serial_resident
import task_card
import submission_preflight_v1 as submission_preflight


SCHEDULING = ContextVar('workflow_scheduling', default=None)
KERNEL = ContextVar('workflow_kernel_directory', default=None)
BASE_CHILD = fresh.scheduler.execute_child


@contextmanager
def kernel_scope(directory):
    directory = Path(directory)
    if KERNEL.get() == directory:
        yield
        return
    policy.verify(directory)
    import evidence_dependencies_v1
    import resumable_storage_v1 as storage
    import workflow_resilience_v1 as resilience
    import unattended_worker_v1 as worker
    import acceptance_timeout_recovery_v1 as timeout
    import stability_preflight_v1 as preflight
    original_popen = subprocess.Popen
    original_compact = storage.compact_copies

    def launch(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and len(command) > 2 and command[2] == str(HERE / 'unattended_worker_v1.py'):
            command = [*command[:2], str(HERE / 'workflow_worker_v1.py'), *command[3:]]
        return original_popen(command, *args, **kwargs)

    def compact(state, **kwargs):
        return evidence.compact_safe(state, original_compact, **kwargs)

    token = KERNEL.set(directory)
    try:
        with ExitStack() as stack:
            stack.enter_context(memory.scope())
            stack.enter_context(fresh.clock.scope())
            stack.enter_context(patch.object(evidence_dependencies_v1, 'inspect_b', evidence.inspect_b))
            stack.enter_context(patch.object(fresh.media, 'resolve_image', evidence.resolve_image))
            stack.enter_context(patch.object(resilience, 'compact_copies', compact))
            stack.enter_context(patch.object(timeout, 'Runner', acceptance.Runner))
            stack.enter_context(patch.object(preflight, 'BASE_PREFLIGHT', acceptance.preflight))
            stack.enter_context(patch.object(worker, 'measurement_scope', acceptance.measurement_scope))
            stack.enter_context(fresh.execution.worker_scope(directory))
            stack.enter_context(patch.object(subprocess, 'Popen', launch))
            yield
    finally:
        KERNEL.reset(token)


@dataclass
class Services:
    directory: Path

    def check(self, state):
        import resource_budget
        return resource_budget.check(state)

    def transports(self, state):
        from provider_route_v1 import Session
        return {role: fresh.transport.Transport(self.directory / 'agents' / role, None, None,
            soft_limits=dict(model_requests=20, known_tokens=160000), budget_guard=lambda: self.check(state),
            session_factory=Session) for role in ROLES}

    def execution(self):
        return kernel_scope(self.directory)

    def elapsed(self):
        return fresh.clock.elapsed(self.directory)


class TimedBackend:
    def read_diagnostic(self, role, identity, include_code=True, pointer=None, offset=0, limit=None):
        result = super().read_diagnostic(role, identity, include_code)
        if pointer is not None or offset or limit is not None:
            result.update(diagnostics.read_detail(self, role, identity, pointer or '', offset,
                24 if limit is None else limit))
        return result

    def diagnostic(self, role, code=None, kind='numeric', method=None, parameters=None,
            reuse_diagnostics=None, historical_attempts=None):
        if code is not None:
            failure = diagnostics.preflight(code)
            if failure:
                return failure
        before_count = self.state.data.get('diagnostics_since_review', 0)
        pending = self.state.data.get('pending')
        result = super().diagnostic(role, code, kind, method, parameters, reuse_diagnostics, historical_attempts)
        if result.get('status') == 'completed' and not result.get('cached') and not result.get('dependency_reuse_of'):
            record = next((row for row in self.state.data.get('diagnostics', []) if row['id'] == result.get('id')), None)
            if record is not None and record.get('scope') == self.state.scope():
                record['geometry_basis'] = diagnostics.geometry_basis(self.state)
                result['geometry_basis'] = record['geometry_basis']
        if kind in ('inspect_b', 'assembly_bundle'):
            result = dict(result, diagnostic_preparation=True)
            accounting = dict(result, new_evidence=False)
        else:
            accounting = result
        diagnostics.account(self.state, accounting, before_count, pending)
        if 'execution_classification' in accounting:
            result['execution_classification'] = accounting['execution_classification']
        return result

    def reinspection_option(self, stage):
        option = super().reinspection_option(stage)
        if option.get('available') or not stage:
            return option
        from workflow_inspection_v1 import option as recovery_option
        return recovery_option(self.state, stage)

    def prepare(self, attempt):
        with metrics.span('input_preparation', self.state.directory):
            return super().prepare(attempt)

    def run_worker(self, root, settings, name='worker'):
        if settings.get('operation') == 'diagnose':
            settings = dict(settings, workflow_diagnostic_output_v1=True)
        category = 'diagnostic' if name != 'worker' else 'stage_' + str(settings.get('stage', 'unknown'))
        if settings.get('stage') == 'assembly' and name == 'worker':
            category = 'assembly_search_and_export' if settings.get('phase') == 'execute' else 'assembly_independent_inspection'
        elif settings.get('stage') in ('mm', 'trellis') and settings.get('phase') == 'execute':
            category = 'generation_' + settings['stage']
        with metrics.span(category, self.state.directory):
            status = super().run_worker(root, settings, name)
        root = Path(root)
        if status != 0 and not (root / 'failure.json').exists():
            log = root.parents[2] / (name + '.log')
            reason = 'Worker exited without a structured failure receipt'
            if log.is_file():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 4096))
                    reason += ': ' + stream.read().decode(errors='replace')[-2400:]
            save(root / 'failure.json', dict(error_type='WorkerExecutionError', category='worker_execution',
                reason=reason, returncode=status, geometry_verdict='not_established', automatic_tool_replay=False))
        return status


class WorkflowMixin:
    def forward_evidence(self, recipient, identities):
        return super().forward_evidence(recipient, evidence.forward(self, recipient, identities))

    def __init__(self, directory):
        self.workflow_binding = policy.verify(directory)
        super().__init__(directory)
        self.services = Services(self.state.directory)
        self.context_details = {}
        self.backend.__class__ = type('CurrentWorkflowBackend', (TimedBackend, self.backend.__class__), {})

    def transports(self):
        return self.services.transports(self.state)

    def snapshot(self, role):
        import full_current_context_v1 as full_context
        with self.services.execution(), metrics.span('snapshot', self.state.directory), full_context.scope(self.state):
            messages = super().snapshot(role)
            import workflow_resources_v1
            messages = workflow_resources_v1.snapshot(messages, self.state, role)
            messages = full_context.enrich(messages, self.state, role)
            projected, details = context.project(messages, self.state, role)
            import review_efficiency_v1 as review_efficiency
            projected = review_efficiency.enrich(self, role, projected)
            from scale_calibration_v1 import enrich as calibration_context
            projected = calibration_context(projected, self.state, role)
            from technical_diagnostics_v1 import enrich as technical_context
            projected = technical_context(projected, self.state, role)
            import workflow_bounded_recovery_v1 as bounded
            if bounded.enabled(self.state):
                bounded.reconcile_review(self.state)
            if full_context.enabled(self.state):
                record = full_context.check_envelope(projected)
                metrics.update(self.state.directory, 'full_current_context', **record)
            self.context_details[role] = details
            return projected

    def execute(self, role, action, args):
        args = actions.validate(self.state, role, action, args)
        from technical_diagnostics_v1 import guard as technical_guard
        technical_guard(self.state, role, action, args)
        original_technical_action = action
        import review_efficiency_v1 as review_efficiency
        review_efficiency.before_execution(self, role, action, args)
        diagnostic_question = None
        if action == 'diagnose' and args.get('bundle') != 'geometry_review_v1':
            diagnostic_question = args.pop('question', None)
        if action == 'diagnose' and args.get('bundle') == 'geometry_review_v1':
            import review_diagnostics_v1
            code = review_diagnostics_v1.program(self.state, role, args)
            args = dict(code=code)
        import workflow_rollback_v1 as upstream
        if action == 'resume_specialist':
            from technical_diagnostics_v1 import final_review_option
            if final_review_option(self.state)['available']:
                args['diagnosis_only'] = True
            if args.get('target_stage') == 'repair' and args.get('diagnosis_only'):
                raise ValueError('Local repair entry and read-only evidence continuation are distinct actions')
        recovery_result = upstream.before_action(self.state, role, action, args)
        if recovery_result is not None:
            return recovery_result
        upstream_before = upstream.option(self.state)
        upstream_arguments = copy.deepcopy(args)
        import workflow_bounded_recovery_v1 as bounded
        if bounded.enabled(self.state):
            args.pop('recovery_assessment', None)
        args.pop('diagnosis_only', None)
        feedback = args.get('downstream_feedback')
        if (not bounded.enabled(self.state) and action == 'escalate'
                and feedback and feedback['usability'] in ('uncertain', 'upstream_rework')):
            feedback['severity'] = 'major'
        if self.state.data['status'] != 'active':
            raise PermissionError('The workflow is not active')
        failure = submission_preflight.submission(action, args)
        if failure:
            return failure
        import geometry_candidate_v1
        geometry_review = geometry_candidate_v1.before_action(self.state, action, args)
        if action == 'read_context':
            if role not in self.context_details:
                self.snapshot(role)
            return context.read_detail(self.context_details[role], self.state, role, args['id'], args['content_hash'])
        if action == 'render_views':
            with self.services.execution():
                return self.backend.diagnostic(role, kind='render_views', parameters=args)
        if action == 'reinspect_stage':
            if not self.backend.reinspection_option(args['stage'])['available']:
                raise ValueError('Bound inspector recovery is no longer available; refresh the evidence')
            action, args = 'execute_stage', dict(args, operation='reinspect')
        if action == 'work_bundle':
            with self.services.execution():
                return bundles.execute(self, role, args)
        if action == 'update_task_card':
            try:
                return task_card.publish(self.state, evidence.prepare_card(self.state, role, args))
            except (ValueError, TypeError, KeyError) as error:
                return dict(status='advisory_update_rejected', reason=str(error), new_evidence=False,
                    geometry_action_blocked=False)
        card = args.pop('task_card', None)
        prepared, card_error = None, None
        if card is not None:
            if role != 'global' or action not in task_card.BUNDLED_ACTIONS:
                raise PermissionError('Advisory task cards do not grant action permissions')
            try:
                prepared = evidence.prepare_card(self.state, role, card)
            except (ValueError, TypeError, KeyError) as error:
                card_error = str(error)
        connection = args.pop('connection_plan', None)
        if (role == 'assembly' and action == 'review_stage' and args.get('stage') == 'candidates'
                and args.get('verdicts') and all(value is True for value in args['verdicts'].values())
                and connection is None):
            raise ValueError('Accept joint candidates with connection_plan: relations and current evidence_ids, in the same review')
        if connection is not None:
            if action != 'review_stage' or args.get('stage') != 'candidates':
                raise ValueError('Declare connection relations at joint candidate review')
            self.validate_connection_plan(connection)
        deferred = args.pop('resume_plan', None)
        if deferred is not None:
            if action != 'pause_task' or role != 'global':
                raise PermissionError('Only global can schedule a supported alternate route')
            deferred = recovery.resume_plan(self.state, deferred)
        route = args.pop('route', None)
        guard = self.state.data.get('workflow', {}).get('route_guard')
        if action == 'resume_specialist' and guard and guard.get('exhausted'):
            if not isinstance(route, str) or len(route.strip()) < 4 or route == self.state.data['workflow'].get('route', 'initial'):
                raise ValueError('Resume an exhausted program route only with a distinct supported route')
            task_card.references(args.get('evidence_ids', []), task_card.evidence(self.state), required=True)
        if action == 'execute_stage' and args.get('operation') == 'register_acceptance':
            self.check_connection_coverage(args)
        post_edit = args.pop('post_edit_diagnosis', None)
        if post_edit is not None:
            stages = ('trellis', 'cleanup', 'solid') if review_efficiency.enabled(self.state) else ('solid',)
            if action != 'execute_stage' or args.get('stage') not in stages or args.get('operation') != 'novel':
                raise ValueError('post_edit_diagnosis requires a fresh authored mesh edit')
            if post_edit.get('bundle') == 'geometry_review_v1':
                import review_diagnostics_v1
                post_edit = dict(code=review_diagnostics_v1.program(self.state, role, post_edit))
            if not isinstance(post_edit.get('code'), str):
                raise ValueError('Supply post-edit diagnostic code or the fixed geometry bundle')
            failure = diagnostics.preflight(post_edit['code'])
            if failure:
                return dict(failure, next_action='Fix post_edit_diagnosis before executing geometry')
        with self.services.execution(), metrics.span('action_' + action, self.state.directory):
            result = super().execute(role, action, args)
            if diagnostic_question is not None:
                result = dict(result, question=diagnostic_question, question_is_metadata=True)
            if post_edit is not None and result.get('status') == 'awaiting_review' and result.get('hard_pass') is True:
                try:
                    measured = self.backend.diagnostic(role, code=post_edit['code'],
                        historical_attempts=post_edit.get('historical_attempts'))
                except (ValueError, PermissionError, OSError) as error:
                    measured = dict(status='failed', reason=str(error), geometry_verdict='not_established')
                result = dict(result, post_edit_diagnosis=measured,
                    next_action='Inspect current receipt, views and post-edit findings; diagnose any missing evidence, '
                        'then review this same artifact. Never replay a completed geometry edit to retry diagnosis.')
        review_efficiency.after_action(self.state, role, action, result)
        if connection is not None and result.get('status') == 'accepted':
            self.state.data.setdefault('workflow', {})['connection_plan'] = dict(connection,
                candidate_hash=self.state.latest('candidates')['artifact_hash'])
        if deferred is not None and self.state.data['status'] == 'paused_needs_evidence':
            self.state.data.setdefault('workflow', {})['defer_after_commit'] = deferred
        if route and action == 'resume_specialist' and result.get('status') == 'specialist_resumed':
            workflow = self.state.data.setdefault('workflow', {})
            workflow.update(route=route, route_guard=None)
        if prepared is not None:
            result['task_card_update'] = task_card.publish(self.state, prepared)
        elif card_error:
            result['task_card_update'] = dict(status='advisory_update_rejected', reason=card_error,
                primary_action_retained=True)
        geometry_candidate_v1.after_action(self.state, geometry_review, result)
        upstream.after_action(self.state, role, action, upstream_arguments, result, upstream_before)
        from technical_diagnostics_v1 import after_action as technical_after
        technical_after(self.state, role, original_technical_action, result)
        self.state.commit()
        return result

    def validate_connection_plan(self, plan):
        if not isinstance(plan, dict) or set(plan) != {'relations', 'evidence_ids'}:
            raise ValueError('Connection plan requires relations and current evidence_ids')
        task_card.references(plan['evidence_ids'], task_card.evidence(self.state), required=True)
        from workflow_connection_v1 import validate
        validate(plan)

    def check_connection_coverage(self, args):
        definition = args.get('parameters', {}).get('definition')
        code = args.get('code')
        if isinstance(code, str):
            compile(code, '<registered_acceptance>', 'exec')
        from authored_acceptance_contract_v1 import definition as validate_definition
        definition = validate_definition(definition)
        workflow = self.state.data.setdefault('workflow', {})
        plan = workflow.get('connection_plan')
        candidate = self.state.latest('candidates')
        if plan and plan.get('candidate_hash') == candidate.get('artifact_hash'):
            from workflow_connection_v1 import validate
            required = validate(plan)
            declared = {row['id'] for row in definition['requirements']}
            if not required <= declared:
                raise ValueError('Acceptance omits required connection measurement IDs in definition.requirements: '
                    + ', '.join(sorted(required - declared)) + '. Declared IDs: ' + ', '.join(sorted(declared))
                    + '. Use the exact planned IDs; executor_checks remain independent and counterexamples reference IDs via violates.')

    def dispatch(self, transaction, record):
        action, arguments, before = record['action'], record['arguments'], record['before']
        signature = object_hash([policy.POLICY, transaction['role'], before, action, arguments])
        transaction.update(status='started', action=action, arguments=arguments, signature=signature)
        self.state.data['repeated'][signature] = self.state.data['repeated'].get(signature, 0) + 1
        self.checkpoint('executing', transaction=transaction['id'], action=action, arguments=arguments, before=before)
        self.state.commit()
        prior = next((row for row in self.state.data['transactions'][:-1]
            if row.get('signature') == signature and row['status'] == 'completed'), None)
        try:
            result = (dict(prior['result'], cached=True, new_evidence=False, new_information=False)
                if prior is not None else self.execute(transaction['role'], action, arguments))
        except actions.contracts.ContractError as error:
            result = recovery.contract_rejection(self.state, transaction['role'], error, action)
        except OSError as error:
            if fresh.policy.classify(error)['scope'] == 'batch':
                raise
            result = dict(status='rejected_by_controller', reason=str(error)[:2200], error_type=type(error).__name__)
        except Exception as error:
            if any(row.get('status') in ('reserved', 'running') for row in self.state.data['attempts']):
                raise
            result = (recovery.controller_failure(self.state, error) if isinstance(error, recovery.CONTROLLER_ERRORS)
                else dict(status='rejected_by_controller', reason=str(error)[:2200], error_type=type(error).__name__))
        recovery.record_failure(self.state, transaction['role'], action, arguments, result,
            self.workflow_binding['settings']['local_program_revisions'])
        self.checkpoint('executed', transaction=transaction['id'], action=action, arguments=arguments,
            before=before, result=result, state_sha256=digest(self.state.directory / 'state.json'))
        self.finish(transaction, before, action, arguments, result)
        recovery.record_contract_failure(self.state, transaction['role'], result,
            self.workflow_binding['settings']['local_program_revisions'])
        deferred = self.state.data.get('workflow', {}).pop('defer_after_commit', None)
        if deferred and not __import__('workflow_bounded_recovery_v1').terminal(self.state):
            recovery.defer(self.state, 'Supported alternative at committed action boundary', deferred)
            if policy.continuous(self.workflow_binding['settings']):
                recovery.resume(self.state)
        import resumable_storage_v1 as storage
        with metrics.span('temporary_cleanup', self.state.directory):
            evidence.compact_safe(self.state, storage.compact_copies)

    def recover(self):
        rows = self.state.data['transactions']
        if rows and rows[-1]['status'] == 'started' and self.journal.exists():
            journal = read(self.journal)
            if (journal.get('phase') == 'executing' and journal.get('action') == 'work_bundle'
                    and journal.get('transaction') == rows[-1]['id']
                    and journal.get('spec_sha256') == digest(self.state.directory / 'spec.json')
                    and journal.get('release_sha256') == digest(self.state.directory / 'release.json')):
                records = self.state.data.get('workflow', {}).get('bundles', [])
                record = records[-1] if records else None
                if (record and record['request_hash'] == object_hash(journal['arguments'])
                        and record['status'] in ('completed', 'stopped', 'running')
                        and all(step['status'] != 'started' for step in record['steps'])):
                    from common import verify
                    current = set(self.state.data['current'].values())
                    for attempt in self.state.data['attempts']:
                        if attempt['id'] in current and attempt.get('files'):
                            verify(self.backend.root(attempt), attempt['files'])
                    for diagnostic in self.state.data.get('diagnostics', []):
                        if diagnostic.get('artifact_files'):
                            verify(self.state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox', diagnostic['artifact_files'])
                    if record['status'] == 'running':
                        record.update(status='stopped', reason='Interrupted between committed steps; inspect completed results before continuing')
                    result = dict(status='work_bundle_' + record['status'], bundle_id=record['id'],
                        steps=record['steps'], recovered_without_replay=True, new_evidence=False)
                    self.finish(rows[-1], journal['before'], 'work_bundle', journal['arguments'], result)
                    return None
        return super().recover()

    def prepare_resume(self):
        if self.state.data['status'] != 'paused_external_service':
            return super().prepare_resume()
        fault = fresh.policy.classify(state=self.state.data,
            ledger=fresh.policy.latest_request(self.state.directory, self.state.data))
        record = self.state.data.setdefault(fresh.policy.POLICY, dict(request_resumes=0))
        if (not fault['retryable'] or self.services.check(self.state)
                or record['request_resumes'] >= self.workflow_binding['settings']['request_resumes']
                or any(row['status'] in ('reserved', 'started', 'uncertain') for row in self.state.data['transactions'])):
            return False
        record['request_resumes'] += 1
        self.state.data.update(status='active', stop_reason=None)
        self.state.commit()
        fresh.policy.event(self.state.directory, 'request_resumed', count=record['request_resumes'],
            tool_replayed=False, counters_reset=False, generation_allowance_added=False)
        return True

    def live(self):
        import resource_budget
        import reliable_transport_v1 as transport_errors
        with memory.scope(), fresh.clock.session(self.state.directory), fresh.clock.scope(), metrics.session(self.state.directory):
            fresh.controllers.verify_run(self.state.directory)
            policy.verify(self.state.directory)
            recovered = self.recover()
            recovery.resume(self.state)
            if not self.prepare_resume():
                return self.finalize()
            workflow = self.state.data.setdefault('workflow', {})
            visits = workflow.get('visits', 0)
            workflow['visits'] = visits + 1
            self.state.commit()
            started = self.services.elapsed()
            setting = 'first_slice_seconds' if not visits else 'recovery_slice_seconds'
            seconds = self.workflow_binding['settings'][setting]
            transports = self.transports()
            while self.state.data['status'] == 'active':
                limit = self.services.check(self.state)
                if limit:
                    resource_budget.pause(self.state, limit)
                    break
                if seconds and not recovered and self.services.elapsed() - started >= seconds:
                    recovery.defer(self.state, 'Activity time slice reached; committed artifacts and all budgets retained')
                    break
                if recovered:
                    transaction = self.state.data['transactions'][-1]
                    record, recovered = recovered, None
                else:
                    role = self.state.role()
                    transaction = dict(id=len(self.state.data['transactions']), role=role, status='reserved', started_at=time.time())
                    self.state.data['transactions'].append(transaction)
                    self.checkpoint('requesting', transaction=transaction['id'])
                    self.state.commit()
                    try:
                        messages, tools = self.snapshot(role), actions.tools(self.state, role)
                        with metrics.span('model_request_' + role, self.state.directory):
                            response = transports[role].request(messages, tools)
                    except transport_errors.RequestBudgetExceeded:
                        transaction.update(status='failed', error_class='RequestBudgetExceeded', finished_at=time.time())
                        limit = self.services.check(self.state)
                        if limit:
                            resource_budget.pause(self.state, limit)
                        else:
                            self.state.data.update(status='paused_resource_budget', stop_reason='Transport budget exhausted')
                            self.state.commit()
                        break
                    except transport_errors.RequestUnavailable:
                        transaction.update(status='failed', error_class='RequestUnavailable', finished_at=time.time())
                        fault = fresh.policy.classify(ledger=fresh.policy.latest_request(self.state.directory, self.state.data))
                        self.state.data.update(status='paused_external_service', execution_failure=fault,
                            stop_reason='Decision request failed before any tool dispatch')
                        self.state.commit()
                        break
                    try:
                        action, arguments = actions.parse(response, self.state, role)
                    except (ValueError, TypeError, KeyError, PermissionError) as error:
                        result = recovery.contract_rejection(self.state, role, error)
                        self.finish(transaction, self.state.scope(), 'malformed_decision', {},
                            result)
                        recovery.record_contract_failure(self.state, role, result,
                            self.workflow_binding['settings']['local_program_revisions'])
                        continue
                    record = self.checkpoint('decided', transaction=transaction['id'], action=action,
                        arguments=arguments, before=self.state.scope())
                self.dispatch(transaction, record)
            return self.finalize()

    def finalize(self):
        if self.state.data['status'] != 'complete':
            self.usage()
            return self.state.data['status']
        path = self.state.directory / 'workflow/delivery.json'
        record = read(path) if path.exists() else dict(status='pending', steps={})
        operations = [('certify', self.certify_experience), ('publish_memory', self.publish_experience),
            ('usage', self.usage), ('archive', self.archive)]
        for name, operation in operations:
            if record['steps'].get(name, {}).get('status') == 'complete':
                continue
            try:
                with metrics.span('delivery_' + name, self.state.directory), memory.scope():
                    operation()
                record['steps'][name] = dict(status='complete')
                save(path, record)
            except Exception as error:
                record.update(status='pending', error_type=type(error).__name__, reason=str(error)[:1200],
                    geometry_accepted=True, retry_without_model_or_geometry=True)
                save(path, record)
                if fresh.policy.classify(error)['scope'] == 'batch':
                    raise
                return 'delivery_pending'
        record.update(status='complete', geometry_accepted=True)
        record.pop('error_type', None)
        record.pop('reason', None)
        save(path, record)
        return 'complete'

    def archive(self):
        if not self.state.spec['key_delivery_v1']['keep_debug']:
            import artifact_retention_v1 as retention
            with memory.scope():
                return retention.compact(self.state.directory, already_locked=True)


class Controller(WorkflowMixin, fresh.EvidenceMixin, memory.MemoryMixin, fresh.controllers.Controller):
    pass


class ResidentController(WorkflowMixin, fresh.EvidenceMixin, memory.MemoryMixin, fresh.controllers.ResidentController):
    pass


def initialize(*args, **kwargs):
    return policy.attach(fresh.initialize(*args, **kwargs), SCHEDULING.get())


def batch_binding(values=None):
    return dict(fresh.BASE_BATCH_BINDING(values), required_runtime=policy.POLICY)


@contextmanager
def runtime_scope(settings=None):
    original_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and len(command) > 4
                and list(command[3:5]) == [str(HERE / 'ops/unattended_v1.py'), 'case']):
            command = [*command[:3], str(HERE / 'ops/workflow_v1.py'), *command[4:]]
        return original_popen(command, *args, **kwargs)

    token = SCHEDULING.set(settings)
    try:
        with ExitStack() as stack:
            stack.enter_context(memory.scope())
            stack.enter_context(fresh.clock.scope())
            stack.enter_context(patch.object(fresh.scheduler, 'initialize', initialize))
            stack.enter_context(patch.object(fresh.scheduler, 'binding', batch_binding))
            stack.enter_context(patch.object(fresh.services, 'ensure', resident_pool.ensure))
            stack.enter_context(patch.object(fresh.services, 'health', resident_pool.health))
            stack.enter_context(patch.object(serial_resident, 'bind_run', resident_pool.bind_run))
            stack.enter_context(patch.object(fresh.controllers, 'ResidentController', ResidentController))
            stack.enter_context(patch.object(subprocess, 'Popen', launch))
            yield
    finally:
        SCHEDULING.reset(token)


def execute_child(batch, row, plan):
    directory = HERE / 'runs' / row['run_name']
    try:
        return BASE_CHILD(batch, row, plan)
    finally:
        fresh.clock.observed_stop(directory, row.get('process'))


def verify_batch(batch):
    with patch.object(fresh.scheduler, 'binding', batch_binding):
        plan = fresh.scheduler.verify_plan(batch)
    record = plan.get(policy.POLICY)
    if not isinstance(record, dict) or record != policy.binding(record.get('settings'),
            review_efficiency=record.get('review_efficiency') == 'review_efficiency_v1'):
        raise ValueError('Workflow entry requires its own frozen new batch')
    return plan


def prepare(config, batch):
    source = read(config)
    predecessor = source.get('wait_for_recovery')
    if predecessor and read(Path(predecessor) / 'queue.json')['status'] != 'finished':
        raise ValueError('Predecessor recovery has not finished')
    settings = policy.settings(source.get('workflow_scheduling'))
    if 'resource_limits' not in source:
        import tempfile
        import json
        source['resource_limits'] = dict(policy.RESOURCE_DEFAULTS)
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.json') as temporary:
            json.dump(source, temporary)
            temporary.flush()
            plan = fresh.scheduler.prepare(temporary.name, batch)
    else:
        plan = fresh.scheduler.prepare(config, batch)
    plan[policy.POLICY] = policy.binding(settings)
    plan[fresh.POLICY] = fresh.binding()
    plan['policy'] = batch_binding(plan['execution'])
    save(Path(batch) / 'plan.json', plan)
    queue = read(Path(batch) / 'queue.json')
    queue['plan_sha256'] = digest(Path(batch) / 'plan.json')
    save(Path(batch) / 'queue.json', queue)
    from workflow_queue_v1 import publish
    publish(batch)
    return plan
