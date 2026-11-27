from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import copy
import importlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from .budget import Budget
from .context import ContextBuilder
from .context_dependencies import current_context_services, names
from .contracts import RunContract, verify_artifacts
from .controller import ControllerServices
from .schema import ROLES
from .services import TransactionServices
from .state_dependencies import current_state_services
from .storage import digest, read


@dataclass(frozen=True)
class ActionServices:
    base: object
    workflow: object
    body: object
    mm: object
    resilience: object
    repair: object
    acceptance: object
    assembly: object
    original: object
    regions: object
    reviews: object
    check_budget: object
    proposal_reuse: object
    resolve_deferred: object
    compact_temporary: object
    emit_event: object


@dataclass(frozen=True)
class BackendServices:
    base: object
    assembly: object
    acceptance: object
    original: object
    roundoff: object
    reuse: object
    runtime: object
    resources: object
    inspection: object
    diagnostics: object
    evidence: object
    metrics: object
    collaboration: object
    role_memory: object
    routing: object
    acceptance_executor: object
    workers: object


@dataclass(frozen=True)
class RuntimeServices:
    policy: object
    clock: object
    metrics: object
    actions: object
    recovery: object
    resources: object
    errors: object
    check: object
    elapsed: object
    transports: object
    now: object


class ProposalReuse:
    def __init__(self):
        self.active = ContextVar('bound_MM_proposal_reuse', default=None)

    @contextmanager
    def scope(self, state, role, reuse):
        if not reuse:
            yield
            return
        token = self.active.set(state)
        try:
            yield
        finally:
            self.active.reset(token)

    def retrieved_current(self, state, role):
        from .memory_routing import retrieved_current
        return state is self.active.get() and role == 'mm' or retrieved_current(state, role)


def emit_event(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def verify_startup(directory, source_root, require_resident=True):
    import compact_memory_runtime_v1 as memory
    import workflow_policy_v1 as workflow
    import stage_workflow_v1 as stages
    import key_delivery_v1 as delivery
    import resident_protocol_v1 as resident
    from common import object_hash

    directory = Path(directory)
    from .evaluation_memory import verify_run
    verify_run(directory)
    if (directory / delivery.MARKER).exists():
        raise ValueError('This run is archived; read delivery/manifest.json rather than resume old workspaces')
    contract = RunContract.from_legacy(directory, source_root, expected_spec=digest(directory / 'spec.json'),
        expected_release=digest(directory / 'release.json'), verify_memory=memory.verify_snapshot)
    spec = contract.record['policies']
    from .operator_policy import configuration as operator_configuration
    operator_configuration(SimpleNamespace(directory=directory, spec=spec))
    from .assembly_display import enabled as display_enabled
    display_enabled(spec)
    from .staged_repair import enabled as staged_enabled
    staged_enabled(spec)
    workflow.verify(directory)
    expected = {stages.ENTRY_POLICY: stages.ENTRY_BINDING, stages.POLICY: stages.policy_binding(),
        stages.GEOMETRY_POLICY: stages.geometry_binding(), stages.EFFICIENCY_POLICY: stages.efficiency_binding(),
        stages.PREPARATION_POLICY: stages.preparation_binding()}
    if any(spec.get(key) != value for key, value in expected.items()) or not spec.get('v1_collaboration'):
        raise ValueError('Only explicitly bound stage workflow runs are supported')
    for name in ('assembly_fit_review_v1', 'assembly_efficiency_v1', 'request_content_schema_v1',
            'completion_uncertainty_v1', 'authored_acceptance_v1', 'acceptance_reuse_v1',
            'trellis_shape_review_v1', 'method_memory_v1', 'roundoff_review_v1', 'execution_reliability_v1',
            'body_repair_guidance_v1', 'repair_tools_v1', 'stability_reliability_v1'):
        module = importlib.import_module(name)
        if spec.get(module.POLICY) != module.policy_binding():
            raise ValueError('Frozen policy changed: ' + name)
    if spec.get('structure_protection_v1') is not False:
        raise ValueError('Frozen B-guided assembly review policy changed')
    binding = spec.get(delivery.POLICY, {})
    if binding != delivery.policy_binding(binding.get('keep_debug', False)):
        raise ValueError('Key delivery must be explicitly frozen in a new v1 run')
    binding = spec.get(resident.POLICY)
    if (require_resident and not binding) or binding and digest(Path(binding['batch']) / 'plan.json') != binding['plan_sha256']:
        raise ValueError('Missing or changed frozen batch plan')
    for name in ('stability_runtime_v1', 'mm_review_efficiency_v1', 'workflow_resilience_v1', 'unattended_policy_v1'):
        importlib.import_module(name).verify_binding(directory)
    memory.verify(directory)
    return contract


def current_services(directory, source_root, *, process_services=None, transport_factory=None, require_resident=True):
    from . import collaboration, deferred, memory_routing, regions, retention, review_context
    from .acceptance import AcceptanceExecutor
    from .backend import GeometryBackend
    from .worker_execution import WorkerExecutor
    from .workers import WorkerRouter, WorkerServices
    import compact_memory_runtime_v1 as memory_runtime
    import compact_memory_store_v1 as memory
    from . import actions
    import workflow_contracts_v1 as contracts
    import workflow_recovery_v1 as recovery
    import workflow_policy_v1 as workflow
    import workflow_metrics_v1 as metrics
    import workflow_evidence_v1 as evidence
    import resumable_storage_v1 as temporary
    import active_time_v1 as clock
    import resource_budget
    import runtime as base_runtime
    import backend as base_backend
    import body_repair_guidance_v1 as body
    import mm_review_efficiency_v1 as mm
    import workflow_resilience_v1 as resilience
    import repair_tools_v1 as repair
    import authored_acceptance_v1 as acceptance
    import assembly_efficiency_v1 as assembly
    import original_assembly_v1 as original
    import unattended_policy_v1 as policy
    import reliable_transport_v1 as errors
    import review_efficiency_v1 as reviews

    directory, source_root = Path(directory), Path(source_root)
    budget = Budget(clock=clock, resources=resource_budget, body=body, now=time.time)
    reuse = ProposalReuse()

    def compact(state, **kwargs):
        return evidence.compact_safe(state, temporary.compact_copies, **kwargs)

    if transport_factory is None:
        from . import transport

        def transport_factory(state):
            from .stage_metrics import request_attribution
            from .operator_policy import request_guard
            return {role: transport.Transport(state.directory / 'agents' / role, None, None,
                soft_limits=dict(model_requests=20, known_tokens=160000), budget_guard=lambda: request_guard(state, budget.check),
                request_metadata=(lambda: request_attribution(state))
                if state.spec.get('stage_observability_v1') is True else None) for role in ROLES}

    runtime = RuntimeServices(policy=policy, clock=clock, metrics=metrics, actions=actions, recovery=recovery,
        resources=resource_budget, errors=errors, check=budget.check, elapsed=clock.elapsed,
        transports=transport_factory, now=time.time)
    base_actions = names(base_runtime, ('ADVISORY_ACTIONS', 'OWNERS', 'STAGES', 'actions', 'object_hash',
        'read', 'save', 'task_card', 'verify'), routing=memory_routing, collaboration=collaboration)
    workflow_actions = SimpleNamespace(actions=actions, bundles=importlib.import_module('workflow_bundles_v1'),
        context=importlib.import_module('workflow_context_v1'), copy=copy,
        diagnostics=importlib.import_module('workflow_diagnostics_v1'), evidence=evidence, metrics=metrics,
        recovery=recovery, submission_preflight=importlib.import_module('submission_preflight_v1'),
        task_card=importlib.import_module('task_card'))
    action_services = ActionServices(base=base_actions, workflow=workflow_actions, body=body, mm=mm,
        resilience=resilience, repair=repair, acceptance=acceptance, assembly=assembly, original=original, regions=regions,
        reviews=names(reviews, ('enabled', 'after_action'), before_execution=review_context.before_execution),
        check_budget=budget.geometry, proposal_reuse=reuse.scope, resolve_deferred=deferred.resolve,
        compact_temporary=compact, emit_event=emit_event)
    processes = process_services or SimpleNamespace(run=subprocess.run, launch=subprocess.Popen, remaining=clock.remaining)
    worker_services = WorkerServices(source_root=source_root, cpu=base_backend.CPU,
        resident=importlib.import_module('resident_protocol_v1'),
        reliability=importlib.import_module('execution_reliability_v1'),
        stability=importlib.import_module('stability_reliability_v1'),
        runtime=importlib.import_module('stability_runtime_v1'), mm=mm, resilience=resilience,
        preparation=importlib.import_module('geometry_preparation_v1'),
        resources=importlib.import_module('resource_validation_recovery_v1'), metrics=metrics,
        uses_generic=importlib.import_module('autonomous').uses_generic,
        executor_factory=lambda run: WorkerExecutor(run, processes))

    def backend_factory(state, own_memory):
        holder = {}

        def role_memory(root, role):
            return own_memory(role) if Path(root).resolve() == (state.directory / 'memory').resolve() else memory.RoleMemory(root, role)

        services = BackendServices(base=base_backend, assembly=assembly, acceptance=acceptance,
            original=original, roundoff=importlib.import_module('roundoff_review_v1'),
            reuse=importlib.import_module('acceptance_reuse_v1'), runtime=worker_services.runtime,
            resources=worker_services.resources, inspection=importlib.import_module('workflow_inspection_v1'),
            diagnostics=workflow_actions.diagnostics, evidence=evidence, metrics=metrics, collaboration=collaboration,
            role_memory=role_memory, routing=reuse,
            acceptance_executor=AcceptanceExecutor(state, lambda: holder['backend'].root(state.latest('assembly'))),
            workers=WorkerRouter(worker_services))
        holder['backend'] = GeometryBackend(state, services)
        return holder['backend']

    transaction_services = TransactionServices(execute_action=None, artifact_root=None, verify_artifacts=verify_artifacts,
        compact_arguments=policy.compact_arguments, compact_result=base_runtime.compact, usage=None,
        emit_event=emit_event, classify_failure=policy.classify, program_recovery=recovery,
        contract_error=contracts.ContractError, continuous=workflow.continuous, compact_temporary=compact,
        span=metrics.span, now=time.time)
    context = current_context_services()
    context = replace(context, base=names(base_runtime, ('INSTRUCTIONS', 'Path', 'RUBRICS', 'STAGES',
        'base64', 'compact', 'io', 'json', 'task_card'), routing=memory_routing, collaboration=collaboration))
    return ControllerServices(state=current_state_services(source_root), backend_factory=backend_factory,
        context=ContextBuilder(context), actions=action_services, transactions=transaction_services, runtime=runtime,
        memory=memory, master_memory=memory_runtime.MASTER,
        verify_run=lambda run: verify_startup(run, source_root, require_resident=require_resident), archive=retention.deliver)
