import copy
import json
from pathlib import Path

from .storage import digest, object_hash


POLICY = 'stage_scoped_repair_review_v1'
RETAINED = 'retained_repair_validation_scopes_v1'
BEFORE = 'before_assembly'
AFTER = 'after_assembly'
INSTRUCTIONS = '''STAGE-SCOPED REPAIR VALIDATION:
Every repair_plan.validation item must have an explicit validation_stages entry, before_assembly or
after_assembly, approved together with the plan BEFORE executing the edit. Do not infer scope from wording.
Before assembly: valid repair geometry and executable tools, approved edit scope, unchanged B and scale,
preserved body/openings and repair fidelity. Missing evidence, a defect, or unknown here blocks repair acceptance.
After assembly ONLY: checks requiring the actual assembled pose, such as axis alignment, unobstructed common
openings, seating, visible interference, rigid pose and assembled export. Do not defer repair integrity or safety.
At repair review, leave every after_assembly item unknown; this permits a trial assembly, NOT final completion.
Do not fabricate a pass before a pose exists. Confirmed failures still block. Measurements remain advisory
under the bound visual policy; this does not add precision thresholds or require full numerical certification.
At assembly review and existing global handoff, submit post_assembly_review in visual_review/acceptance_review,
covering EVERY deferred item against current assembly evidence. Fail, unknown or missing evidence blocks
acceptance. Keep the original repair unknown entries as history; store actual post-assembly conclusions separately.
No new model round or automatic approval is added. Legacy plans without a stage map are all pre-assembly;
only an explicit operator-bound retained-plan scope approval can classify a legacy plan for recovery.'''


def binding():
    folder = Path(__file__).parent
    return dict(version=POLICY, files={name: digest(folder / name) for name in
        ('staged_repair.py', 'state.py', 'collaboration.py', 'actions.py', 'context.py', 'assembly_display.py', 'dependencies.py')})


def enabled(state):
    spec = state if isinstance(state, dict) else state.spec
    value = spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Stage-scoped repair review requires its exact frozen binding')
    from . import agent_quality, assembly_display
    if not agent_quality.enabled(state) or not assembly_display.enabled(state):
        raise ValueError('Stage-scoped repair review requires agent-led quality and display assembly policies')
    return True


def validate_stages(items, stages):
    if not isinstance(stages, dict) or set(stages) != set(items):
        raise ValueError('Explicit validation stages must cover every approved item exactly')
    if any(value not in (BEFORE, AFTER) for value in stages.values()) or BEFORE not in stages.values():
        raise ValueError('Use before_assembly/after_assembly and retain pre-assembly repair checks')
    return copy.deepcopy(stages)


def retained_scope(state, repair, plan, region):
    approval = state.spec.get(RETAINED, {}).get(plan['plan_id'])
    if approval is None:
        return None
    from .collaboration import exact
    exact(approval, 'run_name repair_id artifact_hash plan_id contract_hash review_hash validation_stages source_spec_hash source_display_policy',
        'Retained validation scope approval')
    expected = dict(run_name=Path(state.directory).name, repair_id=repair['id'],
        artifact_hash=repair['artifact_hash'], plan_id=plan['plan_id'],
        contract_hash=region.get('approved_contract_hash'))
    if any(approval[key] != value for key, value in expected.items()):
        raise ValueError('Retained validation scope belongs to different source geometry or approval')
    reviews = [repair.get('review')] + [row.get('review') for row in repair.get('review_history', [])]
    if approval['review_hash'] not in [object_hash(review) for review in reviews if review]:
        raise ValueError('Retained validation scope does not bind the original review')
    return validate_stages(plan['validation'], approval['validation_stages'])


def authorize_retained(state, region, repair):
    if not enabled(state) or repair is None:
        return False
    from . import assembly_display, collaboration
    plan = region.get('repair_plan', {})
    approval = state.spec.get(RETAINED, {}).get(plan.get('plan_id'))
    if approval is None:
        return False
    retained_scope(state, repair, plan, region)
    source_spec = copy.deepcopy(state.spec)
    source_spec.pop(POLICY)
    source_spec.pop(RETAINED)
    source_spec[assembly_display.POLICY] = approval['source_display_policy']
    current = collaboration.basis(state)
    if (object_hash(source_spec) != approval['source_spec_hash']
            or approval['source_spec_hash'] != plan['basis']['spec_hash']
            or dict(plan['basis'], spec_hash=current['spec_hash']) != current):
        raise ValueError('Retained stage-scope approval cannot authorize other spec or source changes')
    if (state.latest('repair') is not repair or region.get('status') != 'approved'
            or region.get('approved_contract_hash') != collaboration.contract_hash(region)
            or repair.get('repair_plan_id') != plan['plan_id']
            or repair.get('region_id') != region['region_id']
            or repair.get('status') not in ('rejected', 'awaiting_review', 'accepted')
            or repair.get('dependencies') != {stage: row['id'] for stage, row in current['stages'].items() if row}
            or repair.get('receipt', {}).get('hard_pass') is not True):
        raise ValueError('Retained stage-scope approval requires unchanged repair, dependencies and region')
    root = Path(state.directory) / 'attempts' / repair['id'] / 'workspace/cases' / state.spec['case_id']
    for name, checksum in repair['files'].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or digest(path) != checksum:
            raise ValueError('Retained repair evidence changed: ' + name)
    return True


def plan_scope(state, repair):
    from . import collaboration
    region = next((row for row in state.data.get('regions', []) if row['region_id'] == repair.get('region_id')), None)
    if not region or region.get('status') != 'approved':
        raise ValueError('Stage-scoped validation requires the approved repair region')
    plan = collaboration.validate_plan(state, region, retained_attempt=repair)
    stages = plan.get('validation_stages')
    if stages is None:
        stages = retained_scope(state, repair, plan, region)
    if stages is None:
        stages = {item: BEFORE for item in plan['validation']}
    return plan, validate_stages(plan['validation'], stages)


def repair_passes(state, repair, assessment):
    plan, stages = plan_scope(state, repair)
    checks = assessment['checks']
    if assessment['plan_id'] != plan['plan_id'] or set(checks) != set(stages):
        raise ValueError('Repair assessment must bind the exact approved validation plan')
    if any(checks[item] == 'pass' for item, stage in stages.items() if stage == AFTER):
        raise ValueError('Post-assembly checks must remain unknown before an assembly exists')
    return (assessment['preservation'] == 'preserved'
        and all(checks[item] == ('pass' if stage == BEFORE else 'unknown') for item, stage in stages.items()))


def rereview_allowed(state):
    if not enabled(state) or state.data.get('status') != 'active' or state.next_stage() != 'repair':
        return False
    if state.data.get('pending') or state.data.get('consultation'):
        return False
    repair = state.latest('repair')
    if not repair or repair.get('status') != 'rejected' or repair.get('stage_scoped_rereview'):
        return False
    assessment = repair.get('repair_assessment')
    if not assessment or assessment['plan_id'] not in state.spec.get(RETAINED, {}):
        return False
    from . import agent_quality
    verdicts = repair.get('review', {}).get('verdicts', {})
    if not verdicts or not all(value is True for value in verdicts.values()):
        return False
    return agent_quality.review_admissible(repair['receipt']) and repair_passes(state, repair, assessment)


def assembly_scope(state, assembly):
    if assembly.get('geometry_source'):
        return None
    repair = state.latest('repair')
    if repair is None:
        return None
    if repair['status'] != 'accepted' or assembly.get('dependencies', {}).get('repair') != repair['id']:
        raise ValueError('Assembly must bind its current accepted repair before deferred validation')
    plan, stages = plan_scope(state, repair)
    assessment = repair.get('repair_assessment')
    if not assessment or not repair_passes(state, repair, assessment):
        raise ValueError('Pre-assembly repair checks must remain valid')
    return repair, plan, [item for item, stage in stages.items() if stage == AFTER]


def post_schema(state, assembly):
    import workflow_contracts_v1 as contracts
    from .assembly_display import IMAGES, MODEL
    scope = assembly_scope(state, assembly)
    if not scope or not scope[2]:
        return None
    field = contracts.field
    check = contracts.closed(dict(status=field('string', enum=['pass', 'fail', 'unknown']),
        observation=contracts.NONEMPTY, evidence_files=field('array', minItems=1, uniqueItems=True,
            items=field('string', enum=[*IMAGES, MODEL]))))
    return contracts.closed(dict(repair_id=contracts.NONEMPTY, repair_hash=contracts.NONEMPTY,
        plan_id=contracts.NONEMPTY, checks=contracts.closed({item: copy.deepcopy(check) for item in scope[2]})))


def visual_schema(state, result):
    if not enabled(state):
        return result
    assembly = state.latest('assembly')
    if assembly is None:
        return result
    extension = post_schema(state, assembly)
    if extension:
        result = copy.deepcopy(result)
        result['properties']['post_assembly_review'] = extension
        result['required'].append('post_assembly_review')
    return result


def verify_post(state, assembly, report, accepting):
    if not enabled(state):
        return
    scope = assembly_scope(state, assembly)
    if not scope or not scope[2]:
        if 'post_assembly_review' in report:
            raise ValueError('No deferred obligations exist for this assembly source')
        return
    repair, plan, items = scope
    submitted = report['post_assembly_review']
    if (submitted['repair_id'], submitted['repair_hash'], submitted['plan_id']) != (
            repair['id'], repair['artifact_hash'], plan['plan_id']):
        raise ValueError('Post-assembly review source version changed')
    source_name = 'outputs/stage_repair/repaired.npz'
    source_hash = repair.get('files', {}).get(source_name)
    for attempt in (repair, assembly):
        path = Path(state.directory) / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id'] / source_name
        if (not source_hash or attempt.get('files', {}).get(source_name) != source_hash
                or path.is_symlink() or not path.is_file() or digest(path) != source_hash):
            raise ValueError('Post-assembly checks must use the unchanged repaired geometry')
    if accepting and any(submitted['checks'][item]['status'] != 'pass' for item in items):
        raise ValueError('Every deferred check must be resolved against the actual assembly before acceptance')


def action_schema(state, role, action, result):
    if not enabled(state):
        return result
    result = copy.deepcopy(result)
    if action == 'propose_region':
        plan = result['properties']['proposal']['properties']['repair_plan']
        plan['properties']['validation_stages'] = dict(type='object', minProperties=1,
            additionalProperties=dict(type='string', enum=[BEFORE, AFTER]),
            description='Map each exact validation item to its execution stage; global approves before editing.')
        plan['required'].append('validation_stages')
    if action == 'review_stage' and state.next_stage() == 'repair':
        result['properties']['repair_assessment']['description'] = INSTRUCTIONS
    return result


def filter_actions(state, role, names):
    if role == 'assembly' and rereview_allowed(state) and 'review_stage' not in names:
        names.append('review_stage')
    return names


def enrich(messages, state, role):
    if not enabled(state) or role not in ('assembly', 'global'):
        return messages
    result = copy.deepcopy(messages)
    result[0]['content'] += '\n' + INSTRUCTIONS
    repair = state.latest('repair')
    payload = dict(policy=POLICY, stage_names=[BEFORE, AFTER])
    if repair and repair.get('repair_assessment'):
        try:
            plan, stages = plan_scope(state, repair)
        except (ValueError, OSError) as error:
            payload.update(scope_unavailable=str(error), rereview_available=False,
                next_step='Use current approved source evidence; stale obligations cannot authorize review or completion.')
            result.append(dict(role='user', content=json.dumps(dict(stage_scoped_validation=payload), ensure_ascii=False)))
            return result
        payload.update(repair_id=repair['id'], repair_hash=repair['artifact_hash'], plan_id=plan['plan_id'],
            validation_stages=stages, checks=repair['repair_assessment']['checks'],
            rereview_available=rereview_allowed(state))
        if payload['rereview_available']:
            payload['current_review_token'] = repair['artifact_hash']
            for message in result:
                if message.get('role') != 'user' or not isinstance(message.get('content'), list):
                    continue
                for part in message['content']:
                    if part.get('type') != 'input_text':
                        continue
                    try:
                        body = json.loads(part['text'])
                    except (ValueError, KeyError):
                        continue
                    if not isinstance(body, dict):
                        continue
                    lifecycle = body.get('review_lifecycle')
                    if isinstance(lifecycle, dict) and lifecycle.get('stage') == 'repair':
                        lifecycle.update(review_ready=True, token=repair['artifact_hash'],
                            stage_scoped_rereview=True, automatic_acceptance=False,
                            next_step='Re-review the unchanged repair under the explicitly approved stage map; do not repeat geometry execution.')
                    scheduler = body.get('scheduler_contract')
                    if body.get('stage') == 'repair' and isinstance(scheduler, dict):
                        scheduler['next_action'] = 'review_stage repair using the retained current artifact_hash and current images'
                    part['text'] = json.dumps(body, ensure_ascii=False)
    result.append(dict(role='user', content=json.dumps(dict(stage_scoped_validation=payload), ensure_ascii=False)))
    return result
