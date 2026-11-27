import copy
import re


def field(kind, **values):
    return dict(type=kind, **values)


def closed(properties, required=None):
    return field('object', properties=properties, additionalProperties=False,
        required=list(properties) if required is None else list(required))


TEXT = field('string')
NONEMPTY = field('string', minLength=1)
EVIDENCE = field('string', minLength=1, maxLength=1200)
TEXTS = field('array', items=TEXT)
IDS = field('array', items=NONEMPTY, minItems=1, maxItems=8, uniqueItems=True)
EVIDENCE_IDS = field('array', items=NONEMPTY, minItems=1)
BOOLEAN = field('boolean')
BODY_STAGES = ('mm', 'trellis', 'cleanup', 'solid')
BODY_ASSESSMENT = closed(dict(
    classification=field('string', enum=['consistent', 'local_detail', 'main_shape_defect', 'unresolved']),
    evidence=EVIDENCE,
    repair_action=field('string', enum=['none', 'mm_geometry_prior', 'mesh_geometry',
        'diagnose_geometry', 'targeted_regeneration']),
    repair_reason=EVIDENCE), required=['classification', 'evidence', 'repair_action'])
PARTNER_REVIEW = closed(dict(token=NONEMPTY,
    observations=field('array', items=EVIDENCE, minItems=1, maxItems=4),
    constraints=field('array', items=EVIDENCE, maxItems=4),
    uncertainties=field('array', items=EVIDENCE, maxItems=4)))
RESUME_PLAN = closed(dict(route=field('string', minLength=4),
    question=field('string', minLength=20), evidence_ids=IDS))
REPAIR_DISPOSITION = closed(dict(attempted=BOOLEAN, reason=EVIDENCE))
PLAN_CHECKS = closed({key: BOOLEAN for key in
    ('cause_supported', 'preservation_addressed', 'verification_executable')})
DOWNSTREAM_FEEDBACK = closed(dict(
    usability=field('string', enum=['usable', 'local_repair', 'upstream_rework', 'uncertain']),
    severity=field('string', enum=['normal', 'major']), hypothesis=NONEMPTY,
    repair_direction=NONEMPTY, preservation_risks=NONEMPTY, evidence_ids=IDS))
REPAIR_ASSESSMENT = closed(dict(plan_id=NONEMPTY,
    checks=field('object', additionalProperties=field('string', enum=['pass', 'fail', 'unknown'])),
    preservation=field('string', enum=['preserved', 'degraded', 'uncertain']), reason=NONEMPTY))
COMPARISON = closed(dict(baseline_version=field(['string', 'null']),
    structure=field('string', enum=['preserved', 'degraded', 'uncertain']),
    fit=field('string', enum=['improved', 'equivalent', 'worse', 'unknown']),
    recommendation=field('string', enum=['prefer_current', 'keep_previous', 'retain_alternative', 'reject']),
    reason=NONEMPTY, evidence_ids=IDS))
ACCEPTANCE_REVIEW = closed(dict(method_id=NONEMPTY, report_sha256=NONEMPTY,
    covered_requirements=field('array', items=NONEMPTY, minItems=1, uniqueItems=True),
    goal_coverage=BOOLEAN, reason=NONEMPTY, unresolved_critical=TEXTS))
DEFERRED_VALIDATION = closed(dict(token=NONEMPTY,
    checks=field('object', additionalProperties=field('string', enum=['pass'])),
    evidence_ids=field('array', items=NONEMPTY, minItems=2, maxItems=2),
    method_id=NONEMPTY, report_sha256=NONEMPTY, covered_requirements=TEXTS, reason=NONEMPTY))
DIAGNOSTIC_EXTENSION = closed(dict(question=field('string', minLength=20, maxLength=1000), evidence_ids=IDS))
RETRY_EXTENSION = closed(dict(reason=NONEMPTY, evidence_ids=EVIDENCE_IDS))
GEOMETRY_HYPOTHESIS = closed(dict(
    supported_structure=field('string', minLength=20, maxLength=1600),
    uncertain_dimensions=field('array', maxItems=6, items=field('string', minLength=1, maxLength=600)),
    preservation=field('string', minLength=20, maxLength=1600), evidence_ids=EVIDENCE_IDS))
METHOD_FEEDBACK = field('array', maxItems=5, items=closed(dict(ref=field('object'),
    disposition=field('string', enum=['applicable', 'inapplicable', 'failed', 'succeeded', 'needs_evidence']),
    reason=NONEMPTY, evidence_ids=EVIDENCE_IDS)))
REWORK_PLAN = field(['object', 'null'], properties=dict(cause=NONEMPTY, change=NONEMPTY,
    expected_check=NONEMPTY, evidence_ids=EVIDENCE_IDS), required=['cause', 'change', 'expected_check', 'evidence_ids'])
TASK_CARD = closed(dict(expected_revision=field('integer', minimum=0),
    confirmed=field('array', maxItems=5, items=closed(dict(text=NONEMPTY, evidence_ids=IDS))),
    uncertain=field('array', maxItems=5, items=closed(dict(text=NONEMPTY, evidence_ids=TEXTS))),
    obstacle=field(['string', 'null']), next_step=closed(dict(
        owner=field('string', enum=['mm', 'trellis', 'assembly', 'global']),
        action=NONEMPTY, expected_check=NONEMPTY)), evidence_ids=IDS))
PLAN_TEXT = field('string', minLength=1, maxLength=400)
PLAN_ITEMS = field('array', minItems=1, maxItems=5, uniqueItems=True, items=PLAN_TEXT)
POINT = field('array', minItems=3, maxItems=3, items=field('number'))
BOX = closed(dict(type=field('string', enum=['box']),
    bounds_mm=field('array', minItems=2, maxItems=2, items=POINT)))
SPHERE = closed(dict(type=field('string', enum=['sphere']), center_mm=POINT,
    radius_mm=field('number', exclusiveMinimum=0)))
REPAIR_EXECUTIONS = {
    'novel': closed(dict(operation=field('string', enum=['novel']),
        code=field('string', minLength=1, maxLength=100000),
        reuse_diagnostics=field('array', maxItems=8, items=NONEMPTY))),
    'default': closed(dict(operation=field('string', enum=['default']), parameters=closed(dict(
        repair_operation=field('string', enum=['identity', 'legacy_sphere_cavity']))))),
    'restore': closed(dict(operation=field('string', enum=['restore']),
        version_id=field('string', minLength=1, maxLength=80))),
}
REPAIR_EXECUTION = closed(dict(operation=field('string', enum=list(REPAIR_EXECUTIONS)),
    code=REPAIR_EXECUTIONS['novel']['properties']['code'],
    reuse_diagnostics=REPAIR_EXECUTIONS['novel']['properties']['reuse_diagnostics'],
    parameters=REPAIR_EXECUTIONS['default']['properties']['parameters'],
    version_id=REPAIR_EXECUTIONS['restore']['properties']['version_id']), required=['operation'])
REPAIR_EXECUTION['description'] = ('For novel, exactly operation, code and reuse_diagnostics (use [] when none). '
    'For default, exactly operation and parameters. For restore, exactly operation and version_id.')
REPAIR_PLAN = closed(dict(problem=PLAN_TEXT, cause=PLAN_TEXT, change=PLAN_TEXT, preserve=PLAN_ITEMS,
    expected_benefit=PLAN_TEXT, risks=PLAN_TEXT, validation=PLAN_ITEMS, exit_condition=PLAN_TEXT,
    execution=REPAIR_EXECUTION))
REGION = closed(dict(coordinate_frame=field('string', enum=['A_native_mm']), model_hash=NONEMPTY,
    reason=field('string', minLength=12), evidence_ids=EVIDENCE_IDS,
    volumes=field('array', minItems=1, maxItems=16, items=closed(dict(
        type=field('string', enum=['box', 'sphere']), bounds_mm=BOX['properties']['bounds_mm'],
        center_mm=POINT, radius_mm=SPHERE['properties']['radius_mm']), required=['type'])),
    repair_plan=REPAIR_PLAN))


class ContractError(ValueError):
    def __init__(self, path, message, expected=None):
        super().__init__(path + ': ' + message)
        self.path = path
        self.action = path.split('.')[0]
        self.expected = copy.deepcopy(expected or {})


def validate(value, schema, path):
    kinds = schema.get('type', [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    matches = {'string': isinstance(value, str), 'object': isinstance(value, dict),
        'array': isinstance(value, list), 'boolean': type(value) is bool,
        'integer': type(value) is int, 'number': type(value) in (int, float), 'null': value is None}
    if kinds and not any(matches.get(kind, False) for kind in kinds):
        raise ContractError(path, 'expected type ' + repr(kinds), schema)
    if 'enum' in schema and value not in schema['enum']:
        raise ContractError(path, 'choose one of ' + repr(schema['enum']), schema)
    if isinstance(value, dict):
        properties = schema.get('properties', {})
        missing = set(schema.get('required', [])) - set(value)
        extra = set(value) - set(properties) if schema.get('additionalProperties') is False else set()
        if missing or extra:
            raise ContractError(path, 'missing=%s unexpected=%s; required=%s allowed=%s' %
                (sorted(missing), sorted(extra), schema.get('required', []), sorted(properties)), schema)
        for name, child in value.items():
            contract = properties.get(name, schema.get('additionalProperties'))
            if isinstance(contract, dict):
                validate(child, contract, path + '.' + name)
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', float('inf')):
            raise ContractError(path, 'array length outside declared bounds', schema)
        if schema.get('uniqueItems') and any(item in value[:index] for index, item in enumerate(value)):
            raise ContractError(path, 'entries must be distinct', schema)
        for index, item in enumerate(value):
            if 'items' in schema:
                validate(item, schema['items'], path + '[' + str(index) + ']')
    if isinstance(value, str):
        if len(value.strip()) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', float('inf')):
            raise ContractError(path, 'text length outside declared bounds', schema)
        if 'pattern' in schema and not re.fullmatch(schema['pattern'], value):
            raise ContractError(path, 'text must match pattern ' + schema['pattern'], schema)
    if type(value) in (int, float):
        import math
        if not math.isfinite(value):
            raise ContractError(path, 'number must be finite', schema)
        if value < schema.get('minimum', float('-inf')) or value > schema.get('maximum', float('inf')):
            raise ContractError(path, 'number outside declared bounds', schema)
        if 'exclusiveMinimum' in schema and value <= schema['exclusiveMinimum']:
            raise ContractError(path, 'number must exceed the declared minimum', schema)
