import copy
from dataclasses import dataclass, replace
from pathlib import Path

from . import action_dispatch, business
from .schema import ROLES
from .state import State
from .storage import digest, object_hash, read, save
from .transactions import TransactionController


@dataclass(frozen=True)
class ControllerServices:
    state: object
    backend_factory: object
    context: object
    actions: object
    transactions: object
    runtime: object
    memory: object
    master_memory: object
    verify_run: object
    archive: object


class Controller:
    def __init__(self, directory, dependencies):
        self.dependencies = dependencies
        self.directory = Path(directory)
        dependencies.verify_run(self.directory)
        self.state = State(self.directory, dependencies.state)
        self.workflow_binding = self.state.spec['workflow_convergence_v1']
        self.memory_root = self.directory / 'memory'
        self.backend = dependencies.backend_factory(self.state, self.memory)
        self.context_details = {}
        self.services = dependencies.runtime
        self.transaction = TransactionController(self.state, replace(dependencies.transactions,
            execute_action=self.execute, usage=lambda state: self.usage(), artifact_root=self.backend.root))
        self.journal = self.transaction.journal

    def snapshot(self, role):
        return self.dependencies.context.snapshot(self, role)

    def execute(self, role, action, arguments):
        return action_dispatch.execute(self, role, action, arguments, self.dependencies.actions)

    def dispatch_business(self, role, action, arguments):
        return business.dispatch(self, role, action, arguments, self.dependencies.actions)

    def dispatch_leaf(self, role, action, arguments):
        return business.dispatch_leaf(self, role, action, arguments, self.dependencies.actions)

    def validate_connection_plan(self, plan):
        return action_dispatch.validate_connection_plan(self, plan, self.dependencies.actions)

    def check_connection_coverage(self, args):
        return action_dispatch.check_connection_coverage(self, args, self.dependencies.actions)

    def checkpoint(self, phase, **fields):
        return self.transaction.checkpoint(phase, **fields)

    def finish(self, transaction, before, action, arguments, result):
        return self.transaction.finish(transaction, before, action, arguments, result)

    def dispatch(self, transaction, record):
        return self.transaction.dispatch(transaction, record)

    def recover(self):
        return self.transaction.recover()

    def memory(self, role):
        return self.dependencies.memory.RoleMemory(self.memory_root, role, self.verify_execution, self.observe_execution)

    def observe_execution(self, role, reference, evidence):
        if evidence.get('hard_pass') is not True or evidence.get('geometry_reasoning'):
            return
        attempt = next((row for row in self.state.data['attempts'] if row['id'] == evidence.get('attempt')), None)
        if attempt is None or not attempt.get('receipt', {}).get('hard_pass'):
            return
        record = self.memory(role).lookup(reference)
        value = dict(owner=role, id=record['id'], definition_hash=object_hash(self.dependencies.memory.definition(record)),
            attempt_id=attempt['id'])
        bindings = self.state.data.setdefault('method_execution_bindings', [])
        if value not in bindings:
            bindings.append(value)

    def current_executions(self, role, reference):
        record = self.memory(role).lookup(reference)
        fingerprint = object_hash(self.dependencies.memory.definition(record))
        return {row['attempt_id'] for row in self.state.data.get('method_execution_bindings', [])
            if row['owner'] == role and row['id'] == record['id'] and row['definition_hash'] == fingerprint}

    def verify_execution(self, role, reference, receipts, completed):
        if completed and self.state.data['status'] != 'complete':
            return False
        identifiers = self.current_executions(role, reference)
        attempts = {row['id']: row for row in self.state.data['attempts']}
        return bool(identifiers) and all(any(attempts.get(key, {}).get('status') == 'accepted'
            and attempts[key].get('receipt') == receipt for key in identifiers) for receipt in receipts)

    def certifiable_experience(self, experience):
        return (not experience.get('geometry_reasoning')
            and experience.get('execution_backed', self.memory(experience['owner']).structured() is None)
            and bool(self.current_executions(experience['owner'], self.dependencies.memory.stable_ref(experience))
                & set(experience['evidence_ids'])))

    def certify_experience(self):
        for experience in self.state.data['experiences']:
            if not self.certifiable_experience(experience):
                continue
            receipts = [row['receipt'] for row in self.state.data['attempts']
                if row['id'] in experience['evidence_ids'] and row['status'] == 'accepted']
            if receipts:
                self.memory(experience['owner']).certify(experience['id'], receipts, completed=True,
                    case_ids=experience.get('case_ids'))

    def publish_experience(self):
        from .evaluation_memory import retain_local
        retained = retain_local(self.state.directory)
        if retained is not None:
            return retained
        library = self.dependencies.memory.Library
        result = library(self.dependencies.master_memory).publish_from(library(self.memory_root))
        save(self.state.directory / 'memory_publication.json', result)
        return result

    def forward_evidence(self, recipient, identities):
        identities = self.dependencies.actions.workflow.evidence.forward(self, recipient, identities)
        if not isinstance(identities, list) or len(identities) > 5 or len(set(identities)) != len(identities):
            raise ValueError('Forward at most five distinct completed diagnostic references')
        records = {row['id']: row for row in self.state.data['diagnostics'] if row['status'] == 'completed'}
        if any(identity not in records for identity in identities):
            raise ValueError('Forward only recorded completed diagnostic evidence')
        if recipient == 'mm' and any(records[identity].get('B_available') for identity in identities):
            raise PermissionError('B-informed diagnostic evidence is withheld from MM')
        self.state.data.setdefault('forwarded_evidence', {})[recipient] = list(identities)
        self.state.data['events'].append(dict(kind='evidence_handoff', recipient=recipient, evidence_ids=list(identities)))

    def diagnostic_window(self):
        pending = self.state.data.get('pending') or {}
        stage = pending.get('from_stage') if pending.get('kind') == 'diagnostic_progress_review' else self.state.next_stage()
        identity = object_hash([stage, self.state.data['current']])
        windows = self.state.data.setdefault(self.dependencies.actions.resilience.POLICY, {}).setdefault('diagnostic_windows', {})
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

    def trial_count(self):
        current = self.state.latest('mm')
        if not current:
            return 0
        policy = self.dependencies.actions.mm
        return sum(row['stage'] == 'mm' and row.get('mm_review_policy') == policy.POLICY
            and not row.get('proposal_reuse') and policy.source_identity(row) == policy.source_identity(current)
            for row in self.state.data['attempts'])

    def trial_limit(self):
        return 2 + int(bool(self.state.data.get(self.dependencies.actions.mm.POLICY, {}).get('retry_extension')))

    def escalate_mm(self):
        self.state.data['pending'] = dict(kind='escalation', source_role='mm', from_stage='mm', target_stage='mm',
            reason='Bounded MM repair window exhausted without an accepted body; repeated numerical/scripting trials are not progress.',
            suggested_action='Review retained proposals, grant at most one causally justified extra CPU trial, or stop this example unresolved and continue the batch.',
            evidence_ids=[self.state.latest('mm')['id']])
        self.state.commit()
        return dict(status='global_coordination_required', geometry_accepted=False, attempts=self.trial_count())

    def usage(self):
        from .stage_metrics import usage
        totals = {}
        for role in ROLES:
            path = self.state.directory / 'agents' / role / 'api_ledger.json'
            ledger = read(path) if path.exists() else []
            measured = usage(ledger)
            totals[role] = dict(calls=len(ledger), reported_tokens=measured['reported_total_tokens'],
                missing_usage=measured['unknown_usage_requests'])
        save(self.state.directory / 'resource_usage.json', dict(roles=totals,
            total_calls=sum(row['calls'] for row in totals.values()),
            reported_tokens=sum(row['reported_tokens'] for row in totals.values()),
            policy='soft_totals_shared_no_progress_guards', main_session_tokens_included=False))

    def prepare_resume(self):
        if self.state.data['status'] != 'paused_external_service':
            return self.state.data['status'] == 'active'
        runtime = self.services
        fault = runtime.policy.classify(state=self.state.data,
            ledger=runtime.policy.latest_request(self.state.directory, self.state.data))
        record = self.state.data.setdefault(runtime.policy.POLICY, dict(request_resumes=0))
        if (not fault['retryable'] or runtime.check(self.state)
                or record['request_resumes'] >= self.workflow_binding['settings']['request_resumes']
                or any(row['status'] in ('reserved', 'started', 'uncertain') for row in self.state.data['transactions'])):
            return False
        record['request_resumes'] += 1
        self.state.data.update(status='active', stop_reason=None)
        self.state.commit()
        runtime.policy.event(self.state.directory, 'request_resumed', count=record['request_resumes'],
            tool_replayed=False, counters_reset=False, generation_allowance_added=False)
        return True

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
                with self.services.metrics.span('delivery_' + name, self.state.directory):
                    operation()
                record['steps'][name] = dict(status='complete')
                save(path, record)
            except Exception as error:
                record.update(status='pending', error_type=type(error).__name__, reason=str(error)[:1200],
                    geometry_accepted=True, retry_without_model_or_geometry=True)
                save(path, record)
                if self.services.policy.classify(error)['scope'] == 'batch':
                    raise
                return 'delivery_pending'
        record.update(status='complete', geometry_accepted=True)
        record.pop('error_type', None)
        record.pop('reason', None)
        save(path, record)
        return 'complete'

    def archive(self):
        return self.dependencies.archive(self.state.directory, already_locked=True)

    def live(self):
        from .execution_loop import run
        return run(self)
