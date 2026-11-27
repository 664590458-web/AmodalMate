import math


VERSION = 'edit_material_diagnostic_v3'
LEGACY_CHANGED_FRACTION = .05
LEGACY_REGION_TOLERANCE_MM3 = 1e-6


def policy_record():
    return dict(version=VERSION, authorization='User approved diagnostic-only fixed-region and 5% material-change checks on 2026-10-22.',
        fixed_region_enforced=False, region_protection_status='disabled_by_user_not_passed',
        region_measurement='diagnostic_only', visible_protection='deferred_not_passed',
        maximum_changed_fraction=None, material_budget_enforced=False,
        material_protection_status='disabled_by_user_not_passed',
        material_measurement='diagnostic_only', legacy_changed_fraction=LEGACY_CHANGED_FRACTION,
        agent_defined_region='future_work_not_implemented',
        B_mutable=False, global_rescale_allowed=False,
        static_fit_collision_and_GLB_checks='unchanged')


def repair_decision(changed_material_mm3, original_volume_mm3, outside_region_mm3):
    values = (changed_material_mm3, original_volume_mm3, outside_region_mm3)
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Repair volumes must be finite')
    if original_volume_mm3 <= 0 or changed_material_mm3 < 0 or outside_region_mm3 < 0:
        raise ValueError('Repair volumes must be nonnegative with positive original volume')
    legacy_material_pass = bool(changed_material_mm3 <= LEGACY_CHANGED_FRACTION * original_volume_mm3)
    return dict(passed=True, material_budget_pass=None, material_budget_enforced=False,
        material_protection_status='disabled_by_user_not_passed',
        legacy_material_would_pass=legacy_material_pass, legacy_changed_fraction=LEGACY_CHANGED_FRACTION,
        maximum_changed_fraction=None,
        edit_region_policy=VERSION, fixed_region_enforced=False,
        region_protection_status='disabled_by_user_not_passed',
        legacy_region_would_pass=bool(outside_region_mm3 <= LEGACY_REGION_TOLERANCE_MM3),
        legacy_region_tolerance_mm3=LEGACY_REGION_TOLERANCE_MM3)
