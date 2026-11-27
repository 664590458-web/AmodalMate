import time

from .services import RecoveryServices, StateServices


def validate_solid_review(state, *args, **kwargs):
    from . import solid_use
    import workflow_diagnostics_v1 as legacy
    validator = solid_use.validate_review if solid_use.enabled(state) else legacy.validate_solid_review
    return validator(state, *args, **kwargs)


def validate_solid_rework(state, stage, operation, plan):
    from .recovery_dispatch import technical_retry
    if stage == 'solid' and operation == 'novel' and technical_retry(state, stage, operation):
        return
    from .technical_revision import correction_source
    if stage == 'solid' and correction_source(state, stage, operation, plan):
        return
    from .technical_revision import solid_validity_correction
    if solid_validity_correction(state, stage, operation, plan):
        return
    from . import solid_use
    import workflow_diagnostics_v1 as legacy
    validator = solid_use.validate_rework if solid_use.enabled(state) else legacy.validate_solid_rework
    return validator(state, stage, operation, plan)


def current_state_services(workspace_root, now=time.time):
    import authored_acceptance_v1
    from . import collaboration
    import compact_memory_store_v1
    import original_assembly_v1
    import progress_recovery_v1
    import review_efficiency_v1
    import task_card
    import technical_diagnostics_v1
    import workflow_contracts_v1
    import workflow_diagnostics_v1
    import workflow_evidence_v1
    from . import solid_inspection

    recovery = RecoveryServices(ledger=review_efficiency_v1.ledger, contracts=workflow_contracts_v1,
        evidence=task_card.evidence, references=task_card.references,
        forwardable=workflow_evidence_v1.forwardable, collaboration=collaboration)
    return StateServices(recovery=recovery, collaboration=collaboration,
        frozen_snapshot=compact_memory_store_v1.frozen_snapshot,
        followup_stage=technical_diagnostics_v1.followup_stage,
        validate_solid_rework=validate_solid_rework,
        inspection_option=solid_inspection.option,
        validate_solid_review=validate_solid_review,
        now=now, workspace_root=workspace_root, original_assembly=original_assembly_v1,
        acceptance=authored_acceptance_v1, progress=progress_recovery_v1, method_only=True)
