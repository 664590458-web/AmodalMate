import ast


CANDIDATE_FIELDS = {'schema', 'reason', 'candidates'}
CANDIDATE_SCHEMA = 'agent_relation_v1'
PLACEMENT = ('connection_plan belongs to review_stage(stage="candidates"), not candidates.json. '
    'Fix the proposal format only; this is not evidence of defective geometry.')


def candidate_fields(fields):
    missing, unexpected = sorted(CANDIDATE_FIELDS - fields), sorted(fields - CANDIDATE_FIELDS)
    if missing or unexpected:
        raise ValueError('candidates.json top-level fields: missing=' + repr(missing)
            + ', unexpected=' + repr(unexpected) + '. Required exactly schema, reason, candidates. ' + PLACEMENT)


def candidate_header(proposal):
    if not isinstance(proposal, dict):
        raise ValueError('Use sandbox candidates.json as an object with schema, reason, candidates. ' + PLACEMENT)
    candidate_fields(set(proposal))
    if proposal['schema'] != CANDIDATE_SCHEMA:
        raise ValueError('candidates.json.schema must be "agent_relation_v1"; received ' + repr(proposal['schema']))


def literal_proposals(tree):
    imports_json = any(isinstance(node, ast.Import) and any(
        alias.name == 'json' and alias.asname in (None, 'json') for alias in node.names) for node in tree.body)
    if not imports_json:
        return
    json_stores = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
        and node.id == 'json' and isinstance(node.ctx, ast.Store)]
    if json_stores:
        return
    for statement in tree.body:
        if not isinstance(statement, ast.Expr):
            continue
        if not any(isinstance(node, ast.Constant) and node.value == '/work/candidates.json'
                for node in ast.walk(statement)):
            continue
        for call in ast.walk(statement):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name) and call.func.value.id == 'json'
                    and call.func.attr in ('dump', 'dumps') and call.args):
                continue
            value = call.args[0]
            if isinstance(value, ast.Name):
                uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == value.id]
                if len(uses) != 2 or not any(isinstance(node.ctx, ast.Store) for node in uses):
                    continue
                assignments = [node for node in tree.body[:tree.body.index(statement)]
                    if isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == value.id]
                if len(assignments) != 1:
                    continue
                value = assignments[0].value
            if isinstance(value, ast.Dict) and all(isinstance(key, ast.Constant)
                    and isinstance(key.value, str) for key in value.keys):
                fields = {key.value: child for key, child in zip(value.keys, value.values)}
                if fields.get('schema') and isinstance(fields['schema'], ast.Constant) \
                        and fields['schema'].value == CANDIDATE_SCHEMA:
                    yield fields


def submission(action, arguments):
    if action == 'work_bundle':
        for name in ('registration', 'execution'):
            if isinstance(arguments.get(name), dict):
                failure = submission('execute_stage', arguments[name])
                if failure:
                    return dict(failure, bundle_field=name)
        return None
    if action != 'execute_stage' or not isinstance(arguments.get('code'), str):
        return None
    try:
        tree = ast.parse(arguments['code'])
        compile(tree, '<submitted-stage-program>', 'exec')
        if arguments.get('stage') == 'candidates':
            for fields in literal_proposals(tree):
                candidate_fields(set(fields))
    except (SyntaxError, ValueError, TypeError) as error:
        return dict(status='failed', category='submission_contract_error', error_type=type(error).__name__,
            reason=str(error), next_action='Correct this program and resubmit the same stage; no mesh diagnosis or review is needed for an unexecuted submission.',
            tool_executed=False, new_evidence=False, geometry_verdict='not_established', attempt_consumed=False)
    return None
