import re

from common import OWNERS, ROLES, object_hash
from knowledge.lookup import tokens


ISSUES = {
    'duplicate_shell': ['internal_shell', 'multilayer', 'multiple_shells', 'duplicate_internal_shell'],
    'mesh_topology': ['open_boundary', 'inconsistent_winding', 'multiple_components'],
    'degenerate_faces': ['zero_area_face', 'zero_area_faces', 'collinear_face'],
    'missing_interface': ['missing_bore', 'missing_target', 'no_interface', 'blind_recess'],
    'shape_distortion': ['global_distortion', 'wrong_proportions', 'shaft_too_short', 'angular_distortion'],
    'target_identity': ['wrong_target', 'ambiguous_interface', 'target_intent', 'uncertain_target_geometry'],
    'visible_geometry': ['symmetry', 'straight_edges', 'synthetic_guidance', 'seam'],
    'material_support': ['support_rejected', 'ray_miss', 'missing_wall', 'unresolved_material_structure'],
    'bore_geometry': ['existing_bore', 'irregular_bore', 'bore_wall', 'large_bore', 'polygon_error'],
    'export_precision': ['float32_intrusion', 'numerical_collision', 'quantization'],
    'repair_preservation': ['excessive_material_change', 'material_change_exceeded', 'edit_fidelity'],
    'backing_breach': ['bottom_breach', 'thin_backing', 'perforation', 'backing_penetration'],
    'radial_fit': ['undersized_socket_radius', 'strict_radial_and_collision_tolerance'],
    'static_fit': ['collision', 'overlap', 'interference', 'no_feasible_static_assembly'],
    'planar_fit': ['two_surfaces', 'orthogonal', 'planar', 'wall_fit'],
    'pose_alignment': ['center_mismatch', 'translation_search', 'thickness_alignment'],
    'engagement': ['shallow_engagement', 'containment', 'clearance'],
    'execution_environment': ['missing_dependency', 'cleanup_timeout'],
    'artifact_provenance': ['manifest_integrity', 'reinspection'],
    'pose_format': ['pose_records_schema'],
    'coordination': ['handoff', 'repeated_action', 'repetition', 'upstream_failure', 'outside_region'],
}
ALIASES = {alias: code for code, aliases in ISSUES.items() for alias in [code] + aliases}
TAG_ALIASES = {'internal_shell': 'duplicate_shell', 'duplicate_internal_shell': 'duplicate_shell',
    'overlap': 'collision', 'interference': 'collision', 'zero_area_faces': 'zero_area_face'}
CURATED_TAGS = {
    'experience_ca0ed65febeb75181f35': ['cleanup_timeout'],
    'experience_d290aab33a08187df607': ['manifest_integrity', 'reinspection'],
    'experience_e5ddbbe1b43a51e8b382': ['missing_dependency'],
    'experience_20300854724d9533c1cb': ['wall_fit', 'edit_fidelity'],
    'experience_2e346a3c066655002a38': ['shallow_engagement', 'collision'],
    'experience_3c021584d220639aecb6': ['thickness_alignment', 'two_surfaces', 'collision'],
    'experience_52476b6aaa3d0a2d9bd9': ['center_mismatch', 'radial_fit'],
    'experience_55d64f5f4d906002a37c': ['center_mismatch', 'radial_fit'],
    'experience_88eab485a2db2077bce0': ['pose_records_schema', 'center_mismatch'],
    'experience_a969dbc633d78b067314': ['translation_search', 'collision'],
    'experience_b55ccd9b4fb5b43ac8ae': ['radial_fit', 'backing_penetration'],
    'experience_e436911c214eda22dc1d': ['radial_fit', 'backing_penetration'],
    'experience_ec33bc9fd6041a0ec7e3': ['shallow_engagement', 'collision'],
}
LINKS = {
    'exact_ray_recheck_v1': [('possible_method', 'trellis', 'shell_selection_v1')],
    'shell_selection_v1': [('diagnose', 'assembly', 'exact_ray_recheck_v1')],
    'trellis_cleanup_before_rejecting_topology': [('possible_method', 'trellis', 'shell_selection_v1'),
        ('possible_method', 'trellis', 'collinear_face_v1')],
    'bore_regularization_v1': [('diagnose', 'assembly', 'existing_bore_localization_v1'),
        ('warning', 'assembly', 'bounded_envelope_edit_is_not_minimal_repair')],
    'precision_export_v1': [('related', 'assembly', 'bore_regularization_v1')],
    'global_distortion_requires_upstream_rework': [('diagnose', 'trellis', 'raw_mesh_diagnosis_then_cleanup_v2')],
    'corner_two_surface_fit_v1': [('warning', 'global', 'global_distortion_requires_upstream_rework')],
}
RELATIONS = {'diagnose', 'possible_method', 'warning', 'related'}
KINDS = {'method', 'diagnostic', 'warning', 'policy'}


def reference(entry):
    return {key: entry[key] for key in ('owner', 'id', 'method_version')}


def identity(ref):
    if ref.get('owner') not in ROLES or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,180}', ref.get('id', '')):
        raise ValueError('Invalid role-scoped memory identity')
    return ref['owner'] + ':' + ref['id']


def canonical(symptoms):
    if not isinstance(symptoms, list) or any(not isinstance(tag, str) or len(tag) > 200 for tag in symptoms):
        raise ValueError('Symptoms must be short string labels')
    return sorted({TAG_ALIASES.get(tag.lower(), tag.lower()) for tag in symptoms})


def normalize(entry):
    result = dict(entry)
    identity(result)
    result.setdefault('method_version', result.get('source_code_sha256') or object_hash(entry))
    result.setdefault('stages', [])
    result.setdefault('failures', [])
    result.setdefault('cross_references', [])
    result['tags'] = sorted(set(result.get('tags', []) + CURATED_TAGS.get(result['id'], [])))
    explicit = result.get('issue_codes', [])
    if not isinstance(explicit, list) or any(code not in ISSUES for code in explicit):
        raise ValueError('Unknown canonical issue code')
    result['issue_codes'] = sorted(set(explicit) | {ALIASES[tag] for tag in result['tags'] if tag in ALIASES})
    result['classification'] = 'classified' if result['issue_codes'] else 'pending'
    maturity = result.get('maturity', '')
    kind = result.get('record_kind')
    if kind is None:
        kind = 'warning' if ('failure' in maturity or result.get('evidence', {}).get('hard_pass') is False) else (
            'diagnostic' if 'diagnostic' in maturity or result.get('operation') == 'exact_rays' else (
                'policy' if 'policy' in maturity else 'method'))
    if kind not in KINDS:
        raise ValueError('Unknown experience kind')
    result['record_kind'] = kind
    if kind in ('warning', 'policy'):
        result['executable'] = False
    text = ' '.join(str(result.get(key, '')) for key in ('conditions', 'exclusions', 'description', 'reminder'))
    if any(pattern in text.lower() for pattern in ('a-only', 'a candidates freeze', 'a-only candidate')):
        result['applicability_notice'] = 'Historical A-only selection rule superseded: current v1 selects interfaces jointly from A/B; historical evidence is unchanged.'
    result.setdefault('links', [])
    result.setdefault('case_ids', [])
    result.setdefault('visibility', 'owner_only')
    return result


def metadata(entry, path):
    keys = ('id', 'owner', 'method_version', 'stages', 'tags', 'issue_codes', 'record_kind',
        'classification', 'conditions', 'exclusions', 'maturity', 'executable', 'case_specific',
        'attachment_type', 'links', 'applicability_notice', 'case_ids', 'operation')
    result = {key: entry[key] for key in keys if key in entry}
    result.update(path=path, content_hash=object_hash(entry), ref=reference(entry),
        summary=str(entry.get('reminder', entry.get('description', entry.get('conditions', ''))))[:300],
        owner_stages=[stage for stage in entry['stages'] if OWNERS.get(stage) == entry['owner']],
        label_tokens=sorted(tokens(' '.join(entry['tags']))),
        prose_tokens=sorted(tokens(' '.join(str(entry.get(key, '')) for key in ('description', 'conditions', 'reminder')))))
    return result


def applicable(entry, stage, attachment_type):
    if stage and entry.get('stages') and stage not in entry['stages']:
        return False
    rectangle = entry['id'] == 'rectangular_relation_and_fit' and attachment_type == 'rectangular_block_in_fixed_recess'
    if entry.get('attachment_type') not in (None, attachment_type) and not rectangle:
        return False
    return not (entry.get('operation') in ('bore', 'precision', 'scaled_precision', 'localize_missing', 'localize_existing')
        and attachment_type != 'round_bore_shaft')


def score(symptoms, entry):
    if not symptoms:
        return 1, 'Own-stage inventory; not proof of applicability'
    codes = {ALIASES.get(tag, tag) for tag in canonical(symptoms)} & set(entry['issue_codes'])
    exact = set(canonical(symptoms)) & set(canonical(entry['tags']))
    query = tokens(' '.join(symptoms))
    labels = set(entry['label_tokens'])
    matched = query & (labels | set(entry['prose_tokens']))
    lexical = 3 * len(query & labels) + len(matched) if len(matched) >= 2 else 0
    return 1000 * len(codes) + 100 * len(exact) + lexical, (
        'Issue matches: ' + ','.join(sorted(codes)) + '; exact tags: ' + ','.join(sorted(exact))
        + '; lexical matches: ' + ','.join(sorted(matched)))
