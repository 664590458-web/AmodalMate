from dataclasses import dataclass

from . import context_sections as sections


@dataclass(frozen=True)
class ContextServices:
    base: object
    geometry: object
    stages: object
    readiness: object
    fit: object
    assembly: object
    content: object
    uncertainty: object
    acceptance: object
    delivery: object
    reuse: object
    shape: object
    methods: object
    roundoff: object
    execution: object
    body: object
    repair: object
    stability: object
    dependencies: object
    mm: object
    resilience: object
    transactions: object
    memory: object
    evidence: object
    resources: object
    full_context: object
    projection: object
    reviews: object
    calibration: object
    technical: object
    bounded: object
    metrics: object


class ContextBuilder:
    def __init__(self, services):
        self.services = services

    def snapshot(self, controller, role):
        services = self.services
        state = controller.state
        with services.metrics.span('snapshot', state.directory), services.full_context.scope(state):
            messages = sections.build_base(controller, role, services)
            for enrich in (
                    sections.add_geometry, sections.add_stages, sections.add_readiness,
                    sections.add_fit, sections.add_assembly, sections.add_content,
                    sections.add_uncertainty, sections.add_acceptance, sections.add_delivery,
                    sections.add_reuse, sections.add_shape, sections.add_methods,
                    sections.add_roundoff, sections.add_execution, sections.add_body,
                    sections.add_repair, sections.add_stability, sections.add_dependencies,
                    sections.add_mm, sections.add_resilience, sections.add_transactions,
                    sections.add_memory, sections.add_evidence):
                messages = enrich(controller, role, messages, services)
            messages = services.resources.snapshot(messages, state, role)
            from . import evidence_handoff
            messages = evidence_handoff.enrich(messages, state, role, services.full_context)
            projected, details = services.projection.project(messages, state, role)
            projected = services.reviews.enrich(controller, role, projected)
            projected = services.calibration.enrich(projected, state, role)
            projected = services.technical.enrich(projected, state, role)
            from .continuation import enrich
            projected = enrich(projected, state, role)
            from . import candidate_selection, readonly_policy
            projected = candidate_selection.enrich(projected, state)
            from .numeric_sandbox import enrich as numeric_enrich
            projected = numeric_enrich(projected, state.spec)
            projected = readonly_policy.enrich(projected, state)
            from .solid_use import enrich as solid_enrich
            projected = solid_enrich(projected, state)
            from .trellis_use import enrich as trellis_enrich
            projected = trellis_enrich(projected, state, role)
            from .cleanup_visual import enrich as cleanup_enrich
            projected = cleanup_enrich(projected, state, role)
            from .solid_preparation import enrich as preservation_enrich
            from .solid_repair_evidence import enrich as solid_repair_enrich
            from .solid_authored import technical_context
            incomplete = technical_context(projected, state, role)
            if incomplete is None:
                projected = preservation_enrich(projected, state, role)
                projected = solid_repair_enrich(projected, state, role)
            else:
                projected = incomplete
            from .recovery_choice import enrich as recovery_enrich
            projected = recovery_enrich(projected, state)
            from .scale_scope import enrich as scale_enrich
            projected = scale_enrich(projected, state, role)
            from .agent_quality import enrich as quality_enrich
            projected = quality_enrich(projected, state)
            from .assembly_display import enrich as display_enrich
            if 'rule_delivery_v1' not in state.spec:
                projected = display_enrich(projected, state)
            from .staged_repair import enrich as staged_enrich
            projected = staged_enrich(projected, state, role)
            from .technical_revision import enrich as revision_enrich
            projected = revision_enrich(projected, state, role)
            if services.bounded.enabled(state):
                services.bounded.reconcile_review(state)
            projected = evidence_handoff.finalize(projected, state, role)
            from .diagnostic_delivery import transform
            projected, diagnostic_delivery = transform(controller, role, projected)
            if diagnostic_delivery is not None:
                services.metrics.update(state.directory, 'diagnostic_delivery', **diagnostic_delivery)
            from .diagnostic_evidence_delivery import transform as deliver_diagnostic_evidence
            projected, evidence_delivery = deliver_diagnostic_evidence(controller, role, projected)
            if evidence_delivery is not None:
                services.metrics.update(state.directory, 'diagnostic_evidence_delivery', **evidence_delivery)
            from .interface_delivery import transform as deliver_interfaces
            projected, interface_delivery = deliver_interfaces(controller, role, projected)
            if interface_delivery is not None:
                services.metrics.update(state.directory, 'interface_delivery', **interface_delivery)
            if services.full_context.enabled(state):
                record = services.full_context.check_envelope(projected)
                services.metrics.update(state.directory, 'full_current_context', **record)
            controller.context_details[role] = details
            return projected
