import copy
from pathlib import Path

from .storage import digest

POLICY = 'global_recovery_choice_v1'
INSTRUCTIONS = '''GLOBAL RECOVERY CHOICE supersedes compulsory local-first routing and mandatory new
numerical diagnostics for reopening an accepted result. Global chooses continue, local repair, redo the
current processing stage, responsible-stage rollback or finish. Prefer the least destructive supported
route, but do not attempt a repair just to unlock rollback. local_repair_status may honestly be uncertain
or available. Give strategy_reason, expected_effect and risks with current authorized evidence; do not
invent an exhausted status or a major-defect label. Before/after images can establish cleanup damage.
Global may correct a mistaken prior acceptance using its existing hash-bound images and a specific missed
visible defect; preserve the original review and explain the correction. No new measurement is mandatory.
Never infer geometric failure from a missing output, calculation limit or uncertain mating hypothesis.
Keep accepted MM/TRELLIS unless there is a specific supported defect in them. A changed cleanup should use
the retained source, not regenerate the object. Global authorizes reopening; specialists perform geometry.
Permissions, current artifact hashes, dependency invalidation, repeat-execution protection, resources and
existing cumulative recovery limits remain hard constraints. No budget reset or automatic acceptance.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    value = state.spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Global recovery choice requires its exact frozen binding')
    return True


def extend_schema(state, role, action, fields):
    if not enabled(state) or role != 'global' or action not in ('rollback', 'restore_version'):
        return
    contracts = state.services.recovery.contracts
    fields.update(strategy_reason=contracts.NONEMPTY, expected_effect=contracts.NONEMPTY, risks=contracts.NONEMPTY,
        visual_evidence=contracts.field('array', items=contracts.closed(dict(
            identity=contracts.NONEMPTY, path=contracts.NONEMPTY, sha256=contracts.NONEMPTY))))


def current_record(state, record):
    if record.get('scope') == state.scope():
        return True
    from .cleanup_visual import enabled as visual_enabled, verify_comparison
    attempt = state.latest('cleanup')
    if (visual_enabled(state) and attempt and attempt.get('status') != 'invalidated'
            and attempt.get('cleanup_visual', {}).get('diagnostic') == record['id']):
        verify_comparison(state, attempt)
        return True
    return False


def recovery_evidence(state, role, available):
    if not enabled(state) or role != 'global':
        return available
    from .evidence_handoff import authorized
    result = dict(available)
    for record in state.data.get('diagnostics', []):
        if (record.get('status') == 'completed' and authorized(state, role, record)
                and current_record(state, record)):
            result[record['id']] = dict(kind='diagnostic', stage=record['stage'],
                result_hash=record.get('result_hash'), scope=record.get('scope'))
    return result


def visual_evidence(state, references):
    from .contracts import contained_file
    from .evidence_handoff import authorized
    from PIL import Image
    verified = []
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {'identity', 'path', 'sha256'}:
            raise ValueError('Visual recovery requires identity, relative image path and hash')
        identity, name = reference['identity'], reference['path']
        attempt = next((row for row in state.data['attempts'] if row['id'] == identity), None)
        if attempt:
            from . import solid_preparation
            solid_image = (solid_preparation.enabled(state.spec) and attempt['stage'] == 'solid'
                and name in ('outputs/solid_repair_final/comparison_shaded.png',
                    'outputs/solid_repair_final/comparison_silhouette.png'))
            if solid_image:
                solid_preparation.comparison(state, attempt)
            if state.data['current'].get(attempt['stage']) != identity or not (name.startswith('inspection/') or solid_image):
                raise ValueError('Recovery image is not from the current authorized artifact')
            root = Path('attempts') / identity / 'workspace/cases' / state.spec['case_id']
            expected = attempt.get('files', {}).get(name)
        else:
            record = next((row for row in state.data['diagnostics'] if row['id'] == identity), None)
            if (not record or record.get('status') != 'completed' or not current_record(state, record)
                    or not authorized(state, 'global', record)):
                raise PermissionError('Recovery diagnostic is not current authorized evidence')
            from .diagnostic_delivery import source
            value, _ = source(state, record)
            names = value.get('media', []) + value.get('images', [])
            if '/' + name not in names or not name.startswith('work/'):
                raise PermissionError('Recovery reference is not a declared diagnostic image')
            root = Path('diagnostics') / identity / 'sandbox'
            expected = record.get('artifact_files', {}).get(name)
        path = contained_file(state.directory, root / name)
        if not expected or expected != reference['sha256'] or digest(path) != expected:
            raise ValueError('Recovery visual evidence hash changed')
        with Image.open(path) as image:
            image.verify()
        verified.append(identity)
    return verified


def check(state, target, assessment):
    for key in ('strategy_reason', 'expected_effect', 'risks'):
        if not isinstance(assessment.get(key), str) or not assessment[key].strip():
            raise ValueError('Global recovery must explain ' + key)
    references = assessment.get('evidence_ids', [])
    visuals = visual_evidence(state, assessment.get('visual_evidence', []))
    if not set(visuals) <= set(references):
        raise ValueError('Recovery image identities must be declared as evidence')
    from .schema import STAGES
    upstream = STAGES.index(target) < STAGES.index('candidates')
    from .evidence_handoff import authorized
    from .diagnostic_delivery import source
    current_diagnostics = []
    for row in state.data['diagnostics']:
        if row['id'] in references and row.get('status') == 'completed' and current_record(state, row):
            if not authorized(state, 'global', row):
                raise PermissionError('Recovery diagnostic has not been authorized for global')
            source(state, row)
            current_diagnostics.append(row['id'])
    if upstream and not visuals and not current_diagnostics:
        raise ValueError('Global recovery needs current visual or completed diagnostic evidence')
    if assessment.get('failure_kind') == 'technical' or upstream and assessment.get('failure_kind') == 'relation_uncertain':
        raise ValueError('Technical failure or relation uncertainty cannot justify upstream geometry rework')
    if upstream and not assessment.get('upstream_defect_confirmed'):
        raise ValueError('Global must identify the actual supported producer defect')
    if assessment.get('responsible_stage') != target:
        raise ValueError('Global target must match its declared responsible stage')


def prevent_repeat(state, stage, operation):
    if not enabled(state):
        return
    from .recovery import data
    fingerprint = data(state).get('action_method')
    if not fingerprint:
        return
    current = state.data.get('current', {})
    from .technical_revision import enabled as revision_enabled, selected_region, region_identity, execution_identity
    selected = selected_region(state) if stage == 'repair' and revision_enabled(state) else None
    for attempt in state.data['attempts']:
        if attempt['stage'] != stage or attempt.get('status') not in ('rejected', 'invalidated', 'technical_blocked'):
            continue
        prior = data(state).get('attempt_methods', {}).get(attempt['id'])
        same_execution = False
        if selected and operation != 'reinspect' and all(current.get(key) == value for key, value in attempt.get('dependencies', {}).items()):
            previous = next((row for row in state.data['regions'] if row['region_id'] == attempt.get('region_id')), None)
            if previous and region_identity(previous) == region_identity(selected) and execution_identity(
                    previous['repair_plan']['execution']) == execution_identity(selected['repair_plan']['execution']):
                same_execution = True
        if (prior == fingerprint or same_execution) and all(current.get(key) == value for key, value in attempt.get('dependencies', {}).items()):
            from .technical_revision import changed_authorization
            if changed_authorization(state, stage, attempt):
                continue
            from .solid_capacity import authorized_capacity_retry
            from .solid_inspection import retry_allowed
            from .solid_resource_retry import retry_allowed as resource_retry_allowed
            from .recovery_dispatch import technical_retry
            if (authorized_capacity_retry(state, attempt, operation) or retry_allowed(state, attempt, operation)
                    or resource_retry_allowed(state, attempt, operation)
                    or technical_retry(state, stage, operation)):
                continue
            raise ValueError('Unchanged failed operation and inputs cannot be replayed; choose a changed executable method')


def method_fingerprint(action, arguments):
    from .storage import object_hash
    parameters = arguments.get('parameters') or {}
    if isinstance(parameters.get('solid_preparation'), dict):
        parameters = dict(parameters, solid_preparation={key: value
            for key, value in parameters['solid_preparation'].items()
            if key not in ('reason', 'evidence_ids', 'protected_openings', 'local_unsuitable_reason')})
    return object_hash(dict(action=action, operation=arguments.get('operation') or 'default',
        code=arguments.get('code'), method=arguments.get('id'), ref=arguments.get('ref'),
        parameters=parameters, reuse_diagnostics=arguments.get('reuse_diagnostics') or []))


def rewrite_rules(text, state):
    if not enabled(state):
        return text
    text = text.replace(
        'why safe downstream repair is unavailable.',
        'why global chooses this recovery route.').replace(
        'upstream geometry cite NEW completed diagnostic/failed independent evidence beyond its acceptance,',
        'upstream geometry cite current authorized visual or diagnostic evidence,').replace(
        'For MM/TRELLIS this must be\na major actual body/structure/material defect, not unknown connectivity or an unsuccessful mating guess.',
        'Do not reopen MM/TRELLIS merely for unknown connectivity or an unsuccessful mating guess.')
    return text + '\n\n' + INSTRUCTIONS


def enrich(messages, state):
    if not enabled(state):
        return messages
    output = copy.deepcopy(messages)
    if 'rule_delivery_v1' not in state.spec:
        output[0]['content'] = rewrite_rules(output[0]['content'], state)
    return output
