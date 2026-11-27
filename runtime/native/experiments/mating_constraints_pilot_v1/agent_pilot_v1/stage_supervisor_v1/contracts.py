STAGES = ['mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly']
RUBRICS = {
    'mm': {'body_consistency': 'Visible body, viewpoint and structural relationships agree with observed A.',
           'target_intent': 'The occluded target matches the requested interface appearance; uncertainty is not a pass.'},
    'trellis': {'body_consistency': 'Multiple views retain the accepted MM body and structural proportions.',
                'target_intent': 'Target appearance and local structure are plausible, not a blind cap substituted for a requested opening.'},
    'cleanup': {'preservation': 'Compare before/after views and geometry; cleanup has not erased interfaces or introduced internal structure.'},
    'scale': {'correspondence': 'A-only observation/scale is credible; image observation pose is not an assembly pose.'},
    'solid': {'material_structure': 'Closed topology alone is insufficient: local wall/cavity and body structure remain supported by A.'},
    'candidates': {'target_identity': 'Location and interface hypotheses have A evidence; ROI center alone is not a target.'},
    'repair': {'edit_fidelity': 'The repaired interface fits the frozen task without unexplained global edits or destroyed structure.'},
    'assembly': {'target_fit': 'Actual intended mating relation is formed, not merely separated/noncolliding parts.'},
}


def default_contract(intent):
    return dict(intent=intent, stages=[dict(id=stage, rubrics=RUBRICS[stage], max_attempts=2) for stage in STAGES],
                numerical=dict(radial_tolerance_mm=.001, collision_volume_mm3=1e-6),
                max_total_attempts=12, max_diagnostics=4, max_rollbacks=2, max_wall_seconds=3600, max_no_progress_reworks=1,
                max_model_requests=32, max_known_tokens=200000, GT_for_prediction=False,
                B_mutable=False, visible_protection='deferred_not_passed', insertion_path_required=False,
                attachment_type='round_bore_shaft', generalized_stage_engine=True)
