from authored_acceptance_contract_v1 import identifier


EXECUTOR_CHECKS = ('full_B_collision', 'proper_rigid_pose', 'B_immutable', 'source_binding',
    'export_recheck', 'separated_negative_controls')
INSTRUCTIONS = ('connection_plan.relations[].measurements contains requirement IDs, not prose, tolerances, '
    'or counterexample names. Use lowercase identifiers matching [a-z][a-z0-9_]{0,63}; declare 1..8 distinct '
    'custom IDs across the entire plan. At register_acceptance, definition.requirements[].id must cover '
    'those exact IDs. Descriptions explain geometry and tolerances; definition requirements freeze numeric '
    'intervals. Targeted offset/tilt/separation tests belong in definition.counterexamples with violates '
    'referencing requirement IDs. Platform checks may instead be listed in relations[].executor_checks '
    'using only the advertised enum. These checks already run independently; declaring them never marks '
    'them passed and cannot substitute for a custom bore/interface relation. A relation needs custom '
    'measurements or executor_checks. The acceptance program, poses, numerical bounds and meaningful '
    'negative controls remain the specialist\'s responsibility. Geometry and global coverage review are unchanged.')


def contract():
    return dict(instructions=INSTRUCTIONS, measurement_id_pattern='[a-z][a-z0-9_]{0,63}',
        total_custom_measurements=dict(minimum=1, maximum=8),
        registration_target='definition.requirements[].id', executor_checks=list(EXECUTOR_CHECKS),
        counterexample_target='definition.counterexamples[].violates', declarations_are_not_passes=True)


def validate(plan):
    if not isinstance(plan, dict) or set(plan) - {'relations', 'evidence_ids', 'candidate_hash'}:
        raise ValueError('Connection plan accepts relations and current evidence_ids')
    relations = plan.get('relations')
    if not isinstance(relations, list) or not 1 <= len(relations) <= 8:
        raise ValueError('Declare one to eight meaningful connection relations')
    relation_ids, measurements = set(), set()
    for row in relations:
        if (not isinstance(row, dict) or not {'id', 'description', 'measurements'} <= set(row)
                or set(row) - {'id', 'description', 'measurements', 'executor_checks'}
                or not isinstance(row['description'], str) or not 12 <= len(row['description']) <= 1600):
            raise ValueError('Each relation needs id, supported description, measurements and optional executor_checks')
        identity = identifier(row['id'])
        if identity in relation_ids:
            raise ValueError('Connection relation IDs must be distinct')
        relation_ids.add(identity)
        custom, checks = row['measurements'], row.get('executor_checks', [])
        if not isinstance(custom, list) or not isinstance(checks, list) or not (custom or checks):
            raise ValueError('Each relation needs custom measurement IDs or independent executor_checks')
        for value in custom:
            try:
                identifier(value)
            except ValueError as error:
                raise ValueError('Connection measurements must be lowercase requirement IDs, not prose; '
                    'put descriptions in description and negative controls in definition.counterexamples') from error
        if len(set(custom)) != len(custom):
            raise ValueError('Duplicate measurement ID within a relation')
        if any(not isinstance(value, str) or value not in EXECUTOR_CHECKS for value in checks):
            raise ValueError('Unknown executor check; custom geometric relations require explicit measurement IDs')
        if len(set(checks)) != len(checks):
            raise ValueError('Duplicate executor check within a relation')
        measurements.update(custom)
    if not 1 <= len(measurements) <= 8:
        raise ValueError('Connection plan must declare 1..8 distinct custom requirement IDs in total, '
            'matching the acceptance definition limit; platform checks and negative controls are not extra requirements')
    return measurements
