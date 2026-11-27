from .storage import digest, object_hash, read, save
from . import recovery as bounded
from .diagnostic_delivery import DeliveryError
from .diagnostic_evidence_delivery import DiagnosticReferenceError


class TransactionController:
    def __init__(self, state, services):
        self.state = state
        self.services = services
        self.workflow_binding = state.spec['workflow_convergence_v1']
        self.journal = state.directory / 'unattended/decision.json'

    def execute(self, role, action, arguments):
        return self.services.execute_action(role, action, arguments)

    def usage(self):
        return self.services.usage(self.state)

    def checkpoint(self, phase, **fields):
        record = dict(phase=phase, spec_sha256=digest(self.state.directory / 'spec.json'),
            release_sha256=digest(self.state.directory / 'release.json'), at=self.services.now(), **fields)
        save(self.journal, record)
        return record

    def finish(self, transaction, before, action, arguments, result):
        transaction.update(status='completed', action=action, result=result, finished_at=self.services.now())
        self.state.data['histories'][transaction['role']].append(dict(action=action,
            arguments=self.services.compact_arguments(arguments), result=self.services.compact_result(result)))
        signature = transaction.get('signature')
        if signature and self.state.data['repeated'].get(signature, 0) >= 3 and self.state.data['status'] == 'active':
            self.state.data['pending'] = dict(kind='repeated_action', reason='Three identical actions on unchanged evidence')
        self.state.progress(before, action, result)
        self.state.commit()
        self.checkpoint('committed', transaction=transaction['id'])
        self.usage()

    def dispatch(self, transaction, record):
        action, arguments, before = record['action'], record['arguments'], record['before']
        from .repair_approval_compatibility import action_signature
        signature = action_signature(self.state, transaction['role'], before, action, arguments)
        from .recovery_dispatch import dispatch_signature
        signature = dispatch_signature(self.state, transaction['role'], action, arguments, signature)
        transaction.update(status='started', action=action, arguments=arguments, signature=signature)
        self.state.data['repeated'][signature] = self.state.data['repeated'].get(signature, 0) + 1
        self.checkpoint('executing', transaction=transaction['id'], action=action, arguments=arguments, before=before)
        self.state.commit()
        prior = next((row for row in reversed(self.state.data['transactions'][:-1])
            if row.get('signature') == signature and row['status'] == 'completed'), None)
        try:
            from .diagnostic_retry import consume
            if consume(self.state, prior):
                prior = None
            result = (dict(prior['result'], cached=True, new_evidence=False, new_information=False)
                if prior is not None else self.execute(transaction['role'], action, arguments))
        except DiagnosticReferenceError as error:
            result = dict(status='rejected_by_controller', reason=str(error),
                error_type=type(error).__name__, category='diagnostic_reference_argument', scope='case',
                corrected_arguments=dict(arguments, **error.arguments),
                geometry_verdict='not_established', automatic_replay=False)
            self.finish(transaction, before, action, arguments, result)
            return
        except DeliveryError as error:
            self.state.data.update(status='paused_evidence_delivery', stop_reason=str(error))
            result = dict(status='paused_evidence_delivery', reason=str(error), error_type=type(error).__name__,
                geometry_verdict='not_established', automatic_replay=False)
            self.state.commit()
            self.finish(transaction, before, action, arguments, result)
            return
        except self.services.contract_error as error:
            result = self.services.program_recovery.contract_rejection(self.state, transaction['role'], error, action)
        except OSError as error:
            if self.services.classify_failure(error)['scope'] == 'batch':
                raise
            result = dict(status='rejected_by_controller', reason=str(error)[:2200], error_type=type(error).__name__)
        except Exception as error:
            if any(row.get('status') in ('reserved', 'running') for row in self.state.data['attempts']):
                raise
            result = (self.services.program_recovery.controller_failure(self.state, error) if isinstance(error, self.services.program_recovery.CONTROLLER_ERRORS)
                else dict(status='rejected_by_controller', reason=str(error)[:2200], error_type=type(error).__name__))
        from .engineering import block, held
        from .recovery_dispatch import reject_loop
        contract_fault = reject_loop(self.state, transaction['role'], action, before, result)
        if contract_fault:
            result = dict(result, **contract_fault, original_result=result)
        if not self.state.data.get('engineering_fault') and result.get('status') in (
                'failed', 'rejected_by_controller', 'controller_failure'):
            fault = block(self.state, result.get('findings', result), location=action,
                inputs=dict(arguments_sha256=object_hash(arguments), scope=before))
            if fault:
                result = dict(result, **fault, original_result=result)
        technical_block = held(self.state)
        if not technical_block:
            self.services.program_recovery.record_failure(self.state, transaction['role'], action, arguments, result,
                self.workflow_binding['settings']['local_program_revisions'])
        self.checkpoint('executed', transaction=transaction['id'], action=action, arguments=arguments,
            before=before, result=result, state_sha256=digest(self.state.directory / 'state.json'))
        self.finish(transaction, before, action, arguments, result)
        if technical_block:
            held(self.state)
            return
        self.services.program_recovery.record_contract_failure(self.state, transaction['role'], result,
            self.workflow_binding['settings']['local_program_revisions'])
        deferred = self.state.data.get('workflow', {}).pop('defer_after_commit', None)
        if deferred and not bounded.terminal(self.state):
            self.services.program_recovery.defer(self.state, 'Supported alternative at committed action boundary', deferred)
            if self.services.continuous(self.workflow_binding['settings']):
                self.services.program_recovery.resume(self.state)
        with self.services.span('temporary_cleanup', self.state.directory):
            self.services.compact_temporary(self.state)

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
                    current = set(self.state.data['current'].values())
                    for attempt in self.state.data['attempts']:
                        if attempt['id'] in current and attempt.get('files'):
                            self.services.verify_artifacts(self.services.artifact_root(attempt), attempt['files'])
                    for diagnostic in self.state.data.get('diagnostics', []):
                        if diagnostic.get('artifact_files'):
                            self.services.verify_artifacts(self.state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox', diagnostic['artifact_files'])
                    if record['status'] == 'running':
                        record.update(status='stopped', reason='Interrupted between committed steps; inspect completed results before continuing')
                    result = dict(status='work_bundle_' + record['status'], bundle_id=record['id'],
                        steps=record['steps'], recovered_without_replay=True, new_evidence=False)
                    self.finish(rows[-1], journal['before'], 'work_bundle', journal['arguments'], result)
                    return None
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
            rows[-1].update(status='failed', error_class='InterruptedBeforeToolDispatch', finished_at=self.services.now())
            self.state.commit()
            self.services.emit_event(dict(run=str(self.state.directory), event='request_checkpoint_recovered',
                transaction=rows[-1]['id'], tool_replayed=False))
            return None
        if record['phase'] == 'decided' and rows[-1]['status'] == 'reserved':
            self.services.emit_event(dict(run=str(self.state.directory), event='saved_decision_recovered',
                transaction=rows[-1]['id'], network_repeated=False))
            return record
        if record['phase'] == 'executed' and digest(self.state.directory / 'state.json') == record['state_sha256']:
            current = set(self.state.data['current'].values())
            for attempt in self.state.data['attempts']:
                if attempt['id'] in current and attempt.get('files'):
                    root = self.state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / self.state.spec['case_id']
                    self.services.verify_artifacts(root, attempt['files'])
            for diagnostic in self.state.data.get('diagnostics', []):
                if diagnostic.get('artifact_files'):
                    self.services.verify_artifacts(self.state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox', diagnostic['artifact_files'])
            self.finish(rows[-1], record['before'], record['action'], record['arguments'], record['result'])
            self.services.emit_event(dict(run=str(self.state.directory), event='action_receipt_recovered',
                transaction=rows[-1]['id'], tool_replayed=False))
            return None
        raise RuntimeError('Tool may have executed without a committed receipt; no automatic replay')
