from copy import deepcopy


PROFILE = {
    'id': 'simple_rectangular_smoke_v1',
    'scope': 'Exploratory workflow, not precision restoration or physical assembly certification',
    'strict_length_mm': .001,
    'strict_collision_mm3': 1e-6,
    'maximum_overlap_fraction_smaller_part': .005,
    'maximum_penetration_cross_section_fraction': .02,
    'maximum_penetration_cap_mm': .5,
    'maximum_clearance_cross_section_fraction': .10,
    'maximum_axis_error_degrees': 10.,
    'minimum_engagement_shorter_fraction': .5,
    'minimum_engagement_A_length_fraction': .25,
    'minimum_A_material_in_recess_fraction': .10,
    'roughness_and_minor_shape_error': 'warning_not_upstream_rejection',
    'raw_topology_defects': 'clean_before_deciding_regeneration',
    'default_identity_repair_then_search': True,
    'GT_not_used_for_prediction': True,
    'thresholds_frozen_before_generation': True,
}


def profile():
    return deepcopy(PROFILE)


CORNER_PROFILE = dict(PROFILE, id='orthogonal_corner_smoke_v1',
    maximum_contact_gap_thickness_fraction=.15,
    maximum_contact_penetration_thickness_fraction=.15,
    minimum_supported_probe_fraction=.5,
    minimum_contact_length_plate_fraction=.3,
    minimum_thickness_overlap_fraction=.5)


def corner_profile():
    return deepcopy(CORNER_PROFILE)


def require_profile(value):
    if value not in (PROFILE, CORNER_PROFILE):
        raise ValueError('A frozen, unmodified exploratory profile is required')
    return deepcopy(value)
