def run(controller):
    from . import operator_policy
    from .rule_delivery import RuleDeliveryError, transform as deliver_rules
    from .interface_delivery import InterfaceDeliveryError
    from .diagnostic_delivery import DeliveryError
    state = controller.state
    services = controller.services
    with services.clock.session(state.directory), services.metrics.session(state.directory):
        controller.dependencies.verify_run(state.directory)
        recovered = controller.recover()
        from .engineering import held
        from .engineering_preflight import ensure
        if held(state) or not ensure(controller):
            return controller.finalize()
        operator_policy.resume(state)
        services.recovery.resume(state)
        if not controller.prepare_resume():
            return controller.finalize()
        workflow = state.data.setdefault('workflow', {})
        visits = workflow.get('visits', 0)
        workflow['visits'] = visits + 1
        state.commit()
        started = services.elapsed(state.directory)
        setting = 'first_slice_seconds' if not visits else 'recovery_slice_seconds'
        seconds = controller.workflow_binding['settings'][setting]
        transports = services.transports(state)
        while state.data['status'] == 'active':
            if held(state):
                break
            if not recovered and operator_policy.boundary(state):
                break
            limit = services.check(state)
            if limit:
                services.resources.pause(state, limit)
                break
            if seconds and not recovered and services.elapsed(state.directory) - started >= seconds:
                services.recovery.defer(state, 'Activity time slice reached; committed artifacts and all budgets retained')
                break
            if recovered:
                transaction = state.data['transactions'][-1]
                record, recovered = recovered, None
            else:
                from .stage_metrics import decision_stage
                role = state.role()
                transaction = dict(id=len(state.data['transactions']), role=role, status='reserved', started_at=services.now())
                if state.spec.get('stage_observability_v1') is True:
                    transaction['stage'] = decision_stage(state)
                state.data['transactions'].append(transaction)
                controller.checkpoint('requesting', transaction=transaction['id'])
                state.commit()
                try:
                    messages, tools = controller.snapshot(role), services.actions.tools(state, role)
                    messages, rule_audit = deliver_rules(controller, role, messages, tools)
                    transports[role].context_audit = getattr(controller, 'interface_delivery_audit', None)
                    with services.metrics.span('model_request_' + role, state.directory):
                        response = transports[role].request(messages, tools)
                except (RuleDeliveryError, InterfaceDeliveryError, DeliveryError) as error:
                    transaction.update(status='failed', error_class=type(error).__name__, finished_at=services.now())
                    state.data.update(status='paused_rule_delivery', stop_reason=str(error))
                    from .technical_revision import enabled as revision_enabled
                    if revision_enabled(state):
                        state.data['execution_failure'] = dict(category='context_delivery', scope='batch',
                            origin='framework_context', error_type=type(error).__name__, reason=str(error),
                            geometry_verdict='not_established', output_valid=None,
                            available_agent_recovery_actions=[], automatic_replay=False)
                    state.commit()
                    break
                except operator_policy.OperatorPause:
                    transaction.update(status='failed', error_class='OperatorPause', finished_at=services.now())
                    operator_policy.pause(state)
                    break
                except services.errors.RequestBudgetExceeded:
                    transaction.update(status='failed', error_class='RequestBudgetExceeded', finished_at=services.now())
                    case_limit = operator_policy.limit(state)
                    if case_limit:
                        operator_policy.stop_budget(state, case_limit)
                        break
                    limit = services.check(state)
                    if limit:
                        services.resources.pause(state, limit)
                    else:
                        state.data.update(status='paused_resource_budget', stop_reason='Transport budget exhausted')
                        state.commit()
                    break
                except services.errors.RequestUnavailable:
                    transaction.update(status='failed', error_class='RequestUnavailable', finished_at=services.now())
                    fault = services.policy.classify(ledger=services.policy.latest_request(state.directory, state.data))
                    state.data.update(status='paused_external_service', execution_failure=fault,
                        stop_reason='Decision request failed before any tool dispatch')
                    state.commit()
                    break
                try:
                    action, arguments = services.actions.parse(response, state, role)
                except (ValueError, TypeError, KeyError, PermissionError) as error:
                    result = services.recovery.contract_rejection(state, role, error)
                    controller.finish(transaction, state.scope(), 'malformed_decision', {}, result)
                    services.recovery.record_contract_failure(state, role, result,
                        controller.workflow_binding['settings']['local_program_revisions'])
                    continue
                record = controller.checkpoint('decided', transaction=transaction['id'], action=action,
                    arguments=arguments, before=state.scope())
            controller.dispatch(transaction, record)
        return controller.finalize()
