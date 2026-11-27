import importlib
from dataclasses import dataclass
from types import MappingProxyType

from .context import ContextServices


@dataclass(frozen=True)
class Names:
    values: object

    def __getattr__(self, name):
        try:
            return self.values[name]
        except KeyError as error:
            raise AttributeError(name) from error


def names(source, required, **overrides):
    values = {name: getattr(source, name) for name in required}
    values.update(overrides)
    return Names(MappingProxyType(values))


def current_context_services():
    from . import media, memory_routing, recovery, review_context
    import runtime
    import stability_reliability_v1 as stability

    modules = dict(
        geometry='geometry_consistency_v1', stages='stage_workflow_v1',
        readiness='workflow_efficiency_v1', fit='assembly_fit_review_v1',
        assembly='assembly_efficiency_v1', content='request_content_schema_v1',
        uncertainty='completion_uncertainty_v1', acceptance='authored_acceptance_v1',
        delivery='key_delivery_v1', reuse='acceptance_reuse_v1',
        shape='trellis_shape_review_v1', methods='method_memory_v1',
        roundoff='roundoff_review_v1', execution='execution_reliability_v1',
        body='body_repair_guidance_v1', repair='repair_tools_v1',
        dependencies='stability_runtime_v1', mm='mm_review_efficiency_v1',
        resilience='workflow_resilience_v1', transactions='unattended_controller_v1',
        memory='compact_memory_runtime_v1', evidence='fresh_evidence_runtime_v1',
        resources='workflow_resources_v1', full_context='full_current_context_v1',
        projection='workflow_context_v1', calibration='scale_calibration_v1',
        technical='technical_diagnostics_v1', metrics='workflow_metrics_v1')
    values = {key: importlib.import_module(module) for key, module in modules.items()}
    values['base'] = names(runtime, ('INSTRUCTIONS', 'Path', 'RUBRICS', 'STAGES',
        'base64', 'collaboration', 'compact', 'io', 'json', 'task_card'), routing=memory_routing)
    values['stability'] = names(stability, ('DEFERRED_INSTRUCTIONS', 'INSTRUCTIONS', 'POLICY',
        'copy', 'deferred', 'json', 'policy_binding', 'read'), append_images=media.append_images)
    values.update(reviews=review_context, bounded=recovery)
    return ContextServices(**values)
