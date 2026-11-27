from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryServices:
    ledger: object
    contracts: object
    evidence: object
    references: object
    forwardable: object
    collaboration: object


@dataclass(frozen=True)
class StateServices:
    recovery: RecoveryServices
    collaboration: object
    frozen_snapshot: object
    followup_stage: object
    validate_solid_rework: object
    inspection_option: object
    validate_solid_review: object
    now: object
    workspace_root: object
    original_assembly: object = None
    acceptance: object = None
    progress: object = None
    method_only: bool = False


@dataclass(frozen=True)
class TransactionServices:
    execute_action: object
    artifact_root: object
    verify_artifacts: object
    compact_arguments: object
    compact_result: object
    usage: object
    emit_event: object
    classify_failure: object
    program_recovery: object
    contract_error: object
    continuous: object
    compact_temporary: object
    span: object
    now: object
