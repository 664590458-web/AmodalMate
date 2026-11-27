import ast
import copy
import hashlib
from pathlib import Path
import time

from . import rule_catalog as catalog
from .storage import digest, object_hash, save


POLICY = 'rule_delivery_v1'
NOTICE = ('Effective system rules: audited duplicates and superseded passages are consolidated; explicitly inactive frozen branches are omitted. '
    'Use the advertised tool JSON schemas for exact fields/types; behavioral obligations below still apply. '
    'This changes neither authorization nor evidence, methods, validators or limits.\n')


class RuleDeliveryError(ValueError):
    pass


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        catalogue_sha256=digest(Path(catalog.__file__)), sources=dict(catalog.SOURCES))


def enabled(state):
    if POLICY not in state.spec:
        return False
    if state.spec[POLICY] != binding():
        raise RuleDeliveryError('Rule delivery requires its exact frozen catalogue and implementation')
    if state.spec.get('workflow_convergence_v1', {}).get('context_mode') != 'full_current_v1':
        raise RuleDeliveryError('Only the audited full_current_v1 rule stack is supported')
    return True


def constants(root):
    result = {}
    for name, checksum in catalog.SOURCES.items():
        path = Path(root) / name
        if path.is_symlink() or not path.is_file() or digest(path) != checksum:
            raise RuleDeliveryError('Rule source missing or changed: ' + name)
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id == 'INSTRUCTIONS' for target in node.targets):
                result[name] = ast.literal_eval(node.value)
        for identity, (filename, prefix) in catalog.BLOCKS.items():
            if filename != name:
                continue
            candidates = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                and isinstance(node.value, str) and node.value.startswith(prefix)]
            if len(candidates) != 1:
                raise RuleDeliveryError('Rule footer is missing or ambiguous: ' + identity)
            result[identity] = candidates[0]
    if set(result) != set(catalog.SOURCES) | set(catalog.BLOCKS):
        raise RuleDeliveryError('Rule catalogue requires literal instruction sources')
    return result


def selected_text(rule, source):
    if 'old' in rule:
        old = rule['old']
    else:
        if source.count(rule['start']) != 1 or source.count(rule['end']) != 1:
            raise RuleDeliveryError('Ambiguous rule boundaries: ' + rule['id'])
        start = source.index(rule['start'])
        end = source.index(rule['end'], start) + len(rule['end'])
        old = source[start:end]
    if not old or source.count(old) != 1:
        raise RuleDeliveryError('Rule source span is not unique: ' + rule['id'])
    return old


def schemas(tools, role):
    result = {}
    prefix = 'act_' + role + '__'
    for tool in tools:
        name = tool.get('name', '')
        definition = tool.get('parameters', {})
        if (tool.get('type') != 'function' or not name.startswith(prefix) or name in result
                or definition.get('type') != 'object' or not isinstance(definition.get('properties'), dict)):
            raise RuleDeliveryError('Unrecognized advertised tool schema')
        result[name[len(prefix):]] = definition
    if len(result) != len(tools):
        raise RuleDeliveryError('Duplicate advertised actions')
    return result


def restore(text, patches):
    for patch in reversed(patches):
        start, replacement = patch['offset'], patch['replacement']
        if text[start:start + len(replacement)] != replacement:
            raise RuleDeliveryError('Rule audit cannot reconstruct its original system text')
        text = text[:start] + patch['original'] + text[start + len(replacement):]
    return text


def schema_covers(action, schema):
    for path, kind in catalog.SCHEMA_PATHS[action].items():
        value = schema
        for key in path.split('.'):
            value = value.get('properties', {}).get(key, {})
        types = value.get('type', [])
        types = [types] if isinstance(types, str) else types
        if kind not in types:
            return False
        if kind == 'array' and value.get('items', {}).get('type') != 'string':
            return False
    if action == 'review_stage':
        verdicts = schema['properties']['verdicts']
        properties = verdicts.get('properties', {})
        if (not properties or verdicts.get('additionalProperties') is not False
                or set(verdicts.get('required', [])) != set(properties)
                or any(value.get('type') != 'boolean' for value in properties.values())):
            return False
    return True


def compile_system(original, source_values, tools, role, spec=None):
    spec = spec or {}
    for required in ('runtime.py', 'workflow_context_v1.py', 'full_current_context_v1.py'):
        if original.count(source_values[required]) != 1:
            raise RuleDeliveryError('Missing or altered required rule block: ' + required)
    offered = schemas(tools, role)
    text, patches, skipped, retained_witnesses = original, [], [], []

    def replace(start, old, new, identity, kind, **evidence):
        nonlocal text
        if text[start:start + len(old)] != old:
            raise RuleDeliveryError('Rule patch source changed: ' + identity)
        patches.append(dict(id=identity, kind=kind, offset=start, original=old, replacement=new, **evidence))
        text = text[:start] + new + text[start + len(old):]

    for name, source in source_values.items():
        while text.count(source) > 1:
            replace(text.index(source), source, '', 'duplicate:' + name, 'exact_duplicate',
                witness_sha256=hashlib.sha256(source.encode()).hexdigest())

    for name, source in source_values.items():
        applicable = [rule for rule in catalog.EDITS if rule['source'] == name]
        if source not in text:
            for rule in applicable:
                skipped.append(dict(id=rule['id'], reason='source_block_not_delivered'))
            continue
        block_start = text.index(source)
        block_end = block_start + len(source)
        for rule in applicable:
            old = selected_text(rule, source)
            if any(witness not in text for witness in rule['witnesses']):
                raise RuleDeliveryError('Missing current replacement authority: ' + rule['id'])
            position = text.find(old, block_start, block_end)
            if position < 0:
                raise RuleDeliveryError('Overlapping rule edits: ' + rule['id'])
            replace(position, old, rule['new'], rule['id'], rule['kind'],
                source=name, witnesses=rule['witnesses'], obligations=rule['obligations'])
            block_end += len(rule['new']) - len(old)
            retained_witnesses.extend(rule['witnesses'])
        if name == 'runtime.py':
            for condition in catalog.CONDITIONALS:
                field = condition['field']
                if field not in spec and not condition.get('absent_means_none'):
                    skipped.append(dict(id=condition['id'], reason='missing_frozen_selector'))
                    continue
                value = spec.get(field)
                if value == condition['equals'] or (value is not None and type(value) is not type(condition['equals'])):
                    skipped.append(dict(id=condition['id'], reason='applicable_or_unknown_condition'))
                    continue
                if field == 'structure_protection_v1' and value is not False:
                    skipped.append(dict(id=condition['id'], reason='unknown_feature_flag'))
                    continue
                lines = [line for line in source.splitlines() if line.startswith(condition['prefix'])]
                if len(lines) != 1:
                    raise RuleDeliveryError('Conditional rule source changed: ' + condition['id'])
                old = lines[0]
                position = text.find(old, block_start, block_end)
                if position < 0:
                    raise RuleDeliveryError('Conditional rule overlaps another edit')
                replace(position, old, '', condition['id'], 'inactive_frozen_branch',
                    selector=dict(field=field, present=field in spec, value=value, applies_when=condition['equals']),
                    obligations=['Only this explicit false conditional branch is omitted; active rules and all evidence remain.'])
                block_end -= len(old)
            for prefix, requirements in catalog.SCHEMAS:
                lines = [line for line in source.splitlines() if line.startswith(prefix)]
                if len(lines) != 1:
                    raise RuleDeliveryError('Unrecognized API prose signature: ' + prefix)
                old = lines[0].partition('. ')[0]
                if not old.endswith('.'):
                    old += '.'
                if not all(action in offered and set(fields) <= set(offered[action]['properties'])
                        and schema_covers(action, offered[action])
                        for action, fields in requirements.items()):
                    skipped.append(dict(id='schema:' + prefix, reason='matching_complete_schema_not_advertised'))
                    continue
                position = text.find(old, block_start, block_end)
                if position < 0:
                    raise RuleDeliveryError('Overlapping schema edit: ' + prefix)
                new = '/'.join(requirements) + ': use the advertised JSON schema.'
                replace(position, old, new, 'schema:' + prefix, 'schema_duplicate',
                    schema_sha256={action: object_hash(offered[action]) for action in requirements},
                    obligations=['Exact advertised schema retained; following behavioral prose unchanged.'])
                block_end += len(new) - len(old)
        retained_witnesses.append(text[block_start:block_end])

    for witness in retained_witnesses:
        if witness not in text:
            raise RuleDeliveryError('A later edit removed surviving rule coverage')
    replace(0, '', NOTICE, 'delivery_notice', 'format_only')
    if restore(text, patches) != original:
        raise RuleDeliveryError('Rule edit audit failed to reconstruct original text')
    return text, dict(patches=patches, skipped=skipped, original_sha256=object_hash(original),
        delivered_sha256=object_hash(text), original_bytes=len(original.encode()),
        delivered_bytes=len(text.encode()), audit_roundtrip=True,
        semantic_equivalence_proven=False, policy_review='Explicit source/witness catalogue; not an automatic semantic proof')


def transform(controller, role, messages, tools):
    state = controller.state
    if not enabled(state):
        return messages, None
    started = time.monotonic()
    if role not in ('mm', 'trellis', 'assembly', 'global'):
        raise RuleDeliveryError('Unknown rule recipient')
    system = [index for index, row in enumerate(messages) if row.get('role') == 'system']
    if system != [0] or not isinstance(messages[0].get('content'), str):
        raise RuleDeliveryError('Expected exactly one structured system policy message')
    try:
        source_values = constants(controller.backend.services.base.HERE)
        compiled, audit = compile_system(messages[0]['content'], source_values, tools, role, state.spec)
        from . import evidence_handoff, solid_use, assembly_display, trellis_use, cleanup_visual, recovery_choice, scale_scope, agent_quality
        scoped = solid_use.rewrite_rules(evidence_handoff.rewrite_rules(compiled, state), state)
        scoped = assembly_display.rewrite_rules(scoped, state)
        scoped = trellis_use.rewrite_rules(scoped, state)
        scoped = cleanup_visual.rewrite_rules(scoped, state)
        scoped = recovery_choice.rewrite_rules(scoped, state)
        scoped = scale_scope.rewrite_rules(scoped, state)
        scoped = agent_quality.rewrite_rules(scoped, state)
        if scoped != compiled:
            audit['patches'].append(dict(id='explicit_evidence_and_solid_scope', kind='explicit_bound_scope',
                offset=0, original=compiled, replacement=scoped,
                bindings={key: state.spec[key] for key in (evidence_handoff.POLICY, solid_use.POLICY,
                    assembly_display.POLICY, trellis_use.POLICY, cleanup_visual.POLICY,
                    recovery_choice.POLICY, scale_scope.POLICY, agent_quality.POLICY) if key in state.spec}))
            compiled = scoped
            if restore(compiled, audit['patches']) != messages[0]['content']:
                raise RuleDeliveryError('Scoped rule change cannot reconstruct its original text')
            audit.update(delivered_sha256=object_hash(compiled), delivered_bytes=len(compiled.encode()))
    except (OSError, SyntaxError, TypeError, KeyError, ValueError) as error:
        if isinstance(error, RuleDeliveryError):
            raise
        raise RuleDeliveryError('Unable to verify system rules: ' + str(error)) from error
    output = copy.deepcopy(messages)
    output[0]['content'] = compiled
    if output[1:] != messages[1:]:
        raise RuleDeliveryError('Rule delivery changed evidence messages')
    audit.update(role=role, policy=binding(), tools_sha256=object_hash(tools),
        evidence_messages_sha256=object_hash(messages[1:]),
        transaction=(state.data.get('transactions') or [{}])[-1].get('id'),
        build_seconds=time.monotonic() - started, extra_model_or_tool_calls=0)
    save(state.directory / 'rule_delivery' / (object_hash(audit) + '.json'), audit)
    return output, audit
