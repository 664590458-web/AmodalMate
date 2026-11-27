from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from pathlib import Path
import time
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save, verify
import workflow_resilience_v1 as previous
import reliable_transport_v1 as transport
from unattended_execution_v1 import worker_scope
from unattended_policy_v1 import (POLICY, INSTRUCTIONS, classify, compact_arguments, event,
    latest_request, verify_binding)


def verify_run(directory):
    verify_binding(directory)
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen runtime changed: ' + filename)
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state['spec_hash'] != object_hash(spec):
        raise ValueError('Frozen run specification changed')
    for side in ('A', 'B'):
        verify(directory / ('input_' + side), read(directory / 'inputs.json')[side])
    for role, checksum in read(directory / 'release.json')['role_catalogs'].items():
        if digest(directory / 'memory' / role / 'catalog.json') != checksum:
            raise ValueError('Frozen role catalog changed')
    from knowledge.store import verify_snapshot
    verify_snapshot(directory / 'memory', state.get('memory_snapshot'))
    return spec, state


class ManagedMixin:
    def __init__(self, directory):
        verify_binding(Path(directory))
        super().__init__(directory)
        self.journal = self.state.directory / 'unattended/decision.json'

    def snapshot(self, role):
        messages = super().snapshot(role)
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages

    def transports(self):
        from resource_budget import check
        from provider_route_v1 import Session
        return {role: transport.Transport(self.state.directory / 'agents' / role, None, None,
            soft_limits=dict(model_requests=20, known_tokens=160000),
            budget_guard=lambda: check(self.state), session_factory=Session) for role in ROLES}

    def checkpoint(self, phase, **fields):
        record = dict(phase=phase, spec_sha256=digest(self.state.directory / 'spec.json'),
            release_sha256=digest(self.state.directory / 'release.json'), at=time.time(), **fields)
        save(self.journal, record)
        return record

    def recover(self):
        rows = self.state.data['transactions']
        unresolved = [row for row in rows if row['status'] in ('reserved', 'started', 'uncertain')]
        if not unresolved:
            return None
        if len(unresolved) != 1 or unresolved[0] is not rows[-1] or not self.journal.exists():
            raise RuntimeError('Uncertain execution has no unique bound checkpoint')
        record = read(self.journal)
        if (record.get('transaction') != rows[-1]['id']
                or record.get('spec_sha256') != digest(self.state.directory / 'spec.json')
                or record.get('release_sha256') != digest(self.state.directory / 'release.json')):
            raise RuntimeError('Recovery checkpoint does not match the current transaction/release')
        if record['phase'] == 'requesting' and rows[-1]['status'] == 'reserved':
            rows[-1].update(status='failed', error_class='InterruptedBeforeToolDispatch', finished_at=time.time())
            self.state.commit()
            event(self.state.directory, 'request_checkpoint_recovered', transaction=rows[-1]['id'], tool_replayed=False)
            return None
        if record['phase'] == 'decided' and rows[-1]['status'] == 'reserved':
            event(self.state.directory, 'saved_decision_recovered', transaction=rows[-1]['id'], network_repeated=False)
            return record
        if record['phase'] == 'executed' and digest(self.state.directory / 'state.json') == record['state_sha256']:
            current = set(self.state.data['current'].values())
            for attempt in self.state.data['attempts']:
                if attempt['id'] in current and attempt.get('files'):
                    root = self.state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / self.state.spec['case_id']
                    verify(root, attempt['files'])
            for diagnostic in self.state.data.get('diagnostics', []):
                if diagnostic.get('artifact_files'):
                    verify(self.state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox', diagnostic['artifact_files'])
            self.finish(rows[-1], record['before'], record['action'], record['arguments'], record['result'])
            event(self.state.directory, 'action_receipt_recovered', transaction=rows[-1]['id'], tool_replayed=False)
            return None
        raise RuntimeError('Tool may have executed without a committed receipt; no automatic replay')

    def finish(self, transaction, before, action, arguments, result):
        from runtime import compact
        transaction.update(status='completed', action=action, result=result, finished_at=time.time())
        self.state.data['histories'][transaction['role']].append(dict(action=action,
            arguments=compact_arguments(arguments), result=compact(result)))
        signature = transaction.get('signature')
        if signature and self.state.data['repeated'].get(signature, 0) >= 3 and self.state.data['status'] == 'active':
            self.state.data['pending'] = dict(kind='repeated_action', reason='Three identical actions on unchanged evidence')
        self.state.progress(before, action, result)
        self.state.commit()
        self.checkpoint('committed', transaction=transaction['id'])
        self.usage()

    def dispatch(self, transaction, record):
        action, arguments, before = record['action'], record['arguments'], record['before']
        signature = object_hash(['v11_engaged_slab_validation', transaction['role'], before, action, arguments])
        transaction.update(status='started', action=action, arguments=arguments, signature=signature)
        self.state.data['repeated'][signature] = self.state.data['repeated'].get(signature, 0) + 1
        self.checkpoint('executing', transaction=transaction['id'], action=action, arguments=arguments, before=before)
        self.state.commit()
        prior = next((row for row in self.state.data['transactions'][:-1]
            if row.get('signature') == signature and row['status'] == 'completed'), None)
        try:
            if prior is not None:
                result = dict(prior['result'], cached=True, new_evidence=False, new_information=False)
            else:
                with worker_scope(self.state.directory):
                    result = self.execute(transaction['role'], action, arguments)
                if action == 'execute_stage' and arguments.get('stage'):
                    attempt = self.state.latest(arguments['stage'])
                    evidence = (attempt or {}).get('receipt', {}).get('evidence', {})
                    if evidence.get('error_type') == 'ExecutionResourceFailure':
                        result['execution_classification'] = dict(category=evidence['category'],
                            geometry_verdict='not_established', retry_same_geometry=False)
        except OSError as error:
            if classify(error)['scope'] == 'batch':
                raise
            result = dict(status='rejected_by_controller', reason=str(error)[:2200],
                error_type=type(error).__name__, execution_classification=classify(error))
        except Exception as error:
            if any(row.get('status') in ('reserved', 'running') for row in self.state.data['attempts']):
                raise
            result = dict(status='rejected_by_controller', reason=str(error)[:2200],
                error_type=type(error).__name__, execution_classification=classify(error))
        self.state.commit()
        self.checkpoint('executed', transaction=transaction['id'], action=action, arguments=arguments,
            before=before, result=result, state_sha256=digest(self.state.directory / 'state.json'))
        self.finish(transaction, before, action, arguments, result)

    def prepare_resume(self):
        from resource_budget import check
        status = self.state.data['status']
        if status != 'paused_external_service':
            return status == 'active'
        fault = classify(state=self.state.data, ledger=latest_request(self.state.directory, self.state.data))
        recovery = self.state.data.setdefault(POLICY, dict(request_resumes=0))
        if (not fault['retryable'] or check(self.state)
                or recovery['request_resumes'] >= self.state.spec[POLICY]['settings']['request_resumes']
                or any(row['status'] in ('reserved', 'started', 'uncertain') for row in self.state.data['transactions'])):
            return False
        recovery['request_resumes'] += 1
        self.state.data.update(status='active', stop_reason=None)
        self.state.commit()
        event(self.state.directory, 'request_resumed', count=recovery['request_resumes'], tool_replayed=False,
            counters_reset=False, generation_allowance_added=False)
        return True

    def live(self):
        from decision import parse_decision, rejection
        from resource_budget import check, pause
        from runtime import ADVISORY_ACTIONS, actions, tool
        verify_run(self.state.directory)
        recovered = self.recover()
        if not self.prepare_resume():
            return self.finalize()
        transports = self.transports()
        try:
            while self.state.data['status'] == 'active':
                limit = check(self.state)
                if limit:
                    pause(self.state, limit)
                    break
                if recovered:
                    transaction = self.state.data['transactions'][-1]
                    record, recovered = recovered, None
                else:
                    role = self.state.role()
                    transaction = dict(id=len(self.state.data['transactions']), role=role,
                        status='reserved', started_at=time.time())
                    self.state.data['transactions'].append(transaction)
                    self.checkpoint('requesting', transaction=transaction['id'])
                    self.state.commit()
                    try:
                        with previous.previous_recovery.decision_scope():
                            response = transports[role].request(self.snapshot(role),
                                [tool(role, bool(self.state.data.get('consultation')))])
                    except transport.RequestBudgetExceeded:
                        transaction.update(status='failed', error_class='RequestBudgetExceeded', finished_at=time.time())
                        evidence = check(self.state)
                        if evidence:
                            pause(self.state, evidence)
                        else:
                            self.state.data.update(status='paused_resource_budget', stop_reason='Transport budget exhausted')
                            self.state.commit()
                        break
                    except transport.RequestUnavailable:
                        transaction.update(status='failed', error_class='RequestUnavailable', finished_at=time.time())
                        fault = classify(ledger=latest_request(self.state.directory, self.state.data))
                        self.state.data.update(status='paused_external_service', execution_failure=fault,
                            stop_reason='Decision request failed before any tool dispatch')
                        self.state.commit()
                        break
                    try:
                        action, arguments = parse_decision(response, role,
                            ADVISORY_ACTIONS if self.state.data.get('consultation') else actions(role))
                    except (ValueError, TypeError, KeyError) as error:
                        self.finish(transaction, self.state.scope(), 'malformed_decision', {}, rejection(error))
                        continue
                    record = self.checkpoint('decided', transaction=transaction['id'], action=action,
                        arguments=arguments, before=self.state.scope())
                self.dispatch(transaction, record)
        finally:
            previous.compact_copies(self.state)
        return self.finalize()

    def finalize(self):
        if self.state.data['status'] == 'complete':
            self.certify_experience()
        self.publish_experience()
        self.usage()
        if self.state.data['status'] == 'complete' and not self.state.spec['key_delivery_v1']['keep_debug']:
            import artifact_retention_v1 as retention
            from method_memory_v1 import BRIDGE_LOCK, export_library
            with BRIDGE_LOCK, patch.object(retention, 'export_library', export_library):
                retention.compact(self.state.directory, already_locked=True)
        return self.state.data['status']


class Controller(ManagedMixin, previous.Controller):
    pass


class ResidentController(ManagedMixin, previous.ResidentController):
    pass
