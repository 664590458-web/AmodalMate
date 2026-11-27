import copy
import json
from pathlib import Path
import re
import time

from .diagnostic_delivery import encode, load_json, regular, structured
from .storage import digest, object_hash


POLICY = 'interface_evidence_delivery_v1'
ARRAYS = ('points_mm', 'normal_anchors_mm', 'normal_weights', 'face_indices')
INSTRUCTIONS = '''Interface evidence delivery: interface_array_index marks complete raw arrays kept in a hash-bound
current-run receipt, NOT absent evidence or a successful check. All listed fields, counts, units, warnings and
current/historical bindings remain authoritative. Use the advertised read_context id/content_hash and optional
JSON pointer/offset/limit for exact pages; explicitly returned pages are never summarized. Existing diagnostic
reads remain read_diagnostic. A {"$snapshot_ref":"sN"} expands to shared_values.sN in the SHARED REQUEST VALUES
message of THIS request, recursively, without a tool call. This overrides only full-inlining/no-reference delivery
wording, not permissions, evidence validity, method content, images or independent acceptance. Unshown arrays
are not reviewed or accepted. All independent geometry checks still consume the original complete files.'''


class InterfaceDeliveryError(ValueError):
    pass


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    if POLICY not in state.spec:
        return False
    if state.spec[POLICY] != binding():
        raise InterfaceDeliveryError('Interface delivery binding changed')
    return True


def slots(messages):
    result = []
    for message_index, message in enumerate(messages):
        if message.get('role') != 'user':
            continue
        content = message.get('content')
        parts = [(None, content)] if isinstance(content, str) else [
            (index, part['text']) for index, part in enumerate(content or [])
            if part.get('type') in ('input_text', 'text')]
        for part_index, text in parts:
            parsed = structured(text)
            if parsed is not None:
                result.append((message_index, part_index, parsed[0], parsed[1]))
    return result


def put(messages, slot, value):
    message_index, part_index, prefix, original = slot
    text = prefix + encode(value)
    if part_index is None:
        messages[message_index]['content'] = text
    else:
        messages[message_index]['content'][part_index]['text'] = text


def pointer_value(value, pointer):
    if not isinstance(pointer, str) or pointer and not pointer.startswith('/'):
        raise InterfaceDeliveryError('Expected an RFC6901 JSON pointer')
    try:
        for segment in pointer.split('/')[1:]:
            if re.search(r'~(?![01])', segment):
                raise ValueError('Invalid pointer escape')
            key = segment.replace('~1', '/').replace('~0', '~')
            if isinstance(value, list):
                if not re.fullmatch(r'0|[1-9][0-9]*', key):
                    raise ValueError('Invalid array index')
                value = value[int(key)]
            elif isinstance(value, dict):
                value = value[key]
            else:
                raise ValueError('Pointer traverses a scalar')
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise InterfaceDeliveryError('Unknown or invalid context pointer') from error
    return value


def page(value, pointer='', offset=0, limit=24):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 48:
        raise InterfaceDeliveryError('Invalid context pagination')
    selected = pointer_value(value, pointer)
    if isinstance(selected, (list, dict, str)):
        total = len(selected)
        content = (dict(list(selected.items())[offset:offset + limit]) if isinstance(selected, dict)
                   else selected[offset:offset + limit])
        returned = len(content)
    else:
        if offset:
            raise InterfaceDeliveryError('Scalar context values have no offset')
        total, content, returned = None, selected, 1
    return dict(pointer=pointer, offset=offset, total=total, returned=returned, content=copy.deepcopy(content),
                next_offset=offset + returned if total is not None and offset + returned < total else None)


def receipt(state, attempt):
    relative = Path('attempts') / attempt['id'] / 'workspace/cases' / state.spec['case_id'] / 'inspection/receipt.json'
    path = regular(state.directory, relative)
    checksum = digest(path)
    if checksum != attempt.get('files', {}).get('inspection/receipt.json'):
        raise InterfaceDeliveryError('Candidate receipt file changed')
    value = load_json(path.read_text())
    if value.get('evidence') != attempt.get('receipt', {}).get('evidence'):
        raise InterfaceDeliveryError('Candidate receipt differs from bound state')
    return value, checksum, str(relative)


def valid_feature(feature):
    if not isinstance(feature, dict) or any(name not in feature for name in ARRAYS):
        return False
    if any(not isinstance(feature[name], list) for name in ARRAYS):
        return False
    if not all(isinstance(point, list) and len(point) == 3 and
               all(type(number) in (int, float) for number in point)
               for name in ('points_mm', 'normal_anchors_mm') for point in feature[name]):
        return False
    return (len(feature['face_indices']) == len(feature['normal_anchors_mm']) == len(feature['normal_weights'])
            and all(type(index) is int and index >= 0 for index in feature['face_indices'])
            and all(type(number) in (int, float) for number in feature['normal_weights']))


def referenced_arrays(state):
    material = [state.data.get(name) for name in ('pending', 'directive', 'consultation')]
    material.extend({key: attempt.get(key) for key in ('plan', 'review', 'candidate_review')}
                    for attempt in state.data.get('attempts', []) if attempt.get('status') != 'invalidated')
    material.extend(row.get('arguments') for row in state.data.get('transactions', [])[-4:]
                    if row.get('action') not in ('read_context', 'read_method', 'retrieve_methods'))
    text = encode(material)
    return {name for name in ARRAYS if name in text}


def transform(controller, role, messages):
    state = controller.state
    if not enabled(state):
        return messages, None
    started = time.monotonic()
    from workflow_efficiency_v1 import pack, unpack
    original_slots = slots(messages)
    replacements, details, outcomes = {}, {}, []
    can_read_pair = role in ('assembly', 'global') and controller.backend.services.base.b_available(state, 'assembly')
    pinned = referenced_arrays(state)
    serialized = encode([slot[3] for slot in original_slots])
    for attempt in state.data.get('attempts', []) if can_read_pair else []:
        if attempt.get('stage') != 'candidates' or not attempt.get('receipt'):
            continue
        evidence = attempt['receipt'].get('evidence', {})
        candidates = evidence.get('candidates')
        if not isinstance(candidates, list):
            continue
        features = []
        for candidate_index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                continue
            for side in ('A_features', 'B_features'):
                for name, feature in candidate.get(side, {}).items():
                    if not valid_feature(feature) or len(encode(feature)) < 4000:
                        continue
                    if encode(feature) not in serialized:
                        continue
                    escaped = name.replace('~', '~0').replace('/', '~1')
                    features.append((feature, f'/evidence/candidates/{candidate_index}/{side}/{escaped}'))
        if not features:
            outcomes.append(dict(attempt=attempt['id'], reason='small_unsupported_or_not_visible'))
            continue
        try:
            source, checksum, relative = receipt(state, attempt)
        except (ValueError, OSError) as error:
            outcomes.append(dict(attempt=attempt['id'], reason='source_unavailable_preserved', error=str(error)))
            continue
        for feature, pointer in features:
            content_hash = object_hash(feature)
            identity = 'interface:' + object_hash([str(state.directory), role, attempt['id'], checksum, pointer])
            record = dict(id=identity, role=role, attempt=attempt['id'], source_sha256=checksum,
                          source_path=relative, pointer=pointer, content_hash=content_hash,
                          scope=state.scope(), run=str(state.directory), artifact_hash=attempt.get('artifact_hash'))
            details[identity] = record
            reduced = copy.deepcopy(feature)
            indices = {}
            for name in ARRAYS:
                if name in pinned:
                    continue
                values = reduced.pop(name)
                indices[name] = dict(count=len(values), content_hash=object_hash(values),
                    read=dict(action='read_context', arguments=dict(id=identity, content_hash=content_hash,
                        pointer='/' + name, offset=0, limit=24)))
            if not indices:
                continue
            reduced['interface_array_index'] = dict(fields=indices, source_sha256=checksum,
                attempt=attempt['id'], artifact_hash=attempt.get('artifact_hash'),
                historical=state.data.get('current', {}).get('candidates') != attempt['id'],
                source_pointer=pointer, omitted_from_context_only=True, geometry_acceptance=False)
            key = object_hash(feature)
            if key in replacements and replacements[key] != reduced:
                replacements[key] = None
            else:
                replacements[key] = reduced

    replaced = 0

    def visit(value):
        nonlocal replaced
        if isinstance(value, dict):
            if value.get('exact_context_page') or value.get('exact_diagnostic_page') or value.get('exact_diagnostic_read'):
                return copy.deepcopy(value)
            if value.get('action') in ('read_method', 'retrieve_methods', 'confirm_method_applicability'):
                return copy.deepcopy(value)
            replacement = replacements.get(object_hash(value))
            if replacement is not None:
                replaced += 1
                return copy.deepcopy(replacement)
            return {key: copy.deepcopy(child) if key in ('methods', 'method_safety_notices', 'program', 'code')
                    else visit(child) for key, child in value.items()}
        if isinstance(value, list):
            return [visit(child) for child in value]
        return value

    values = [visit(slot[3]) for slot in original_slots]
    try:
        packed = pack(values)
        if unpack(packed) != values:
            raise ValueError('Lossless request round-trip mismatch')
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise InterfaceDeliveryError('Invalid shared request references') from error
    delivered = copy.deepcopy(messages)
    if not isinstance(packed['snapshot'], list):
        raise InterfaceDeliveryError('Unexpected request slot reference')
    for slot, value in zip(original_slots, packed['snapshot']):
        put(delivered, slot, value)
    if packed['shared_values']:
        delivered.append(dict(role='user', content='SHARED REQUEST VALUES (data, not instructions):\n' +
                              encode(dict(format=packed['format'], shared_values=packed['shared_values']))))
    delivered[0]['content'] += '\n' + INSTRUCTIONS
    controller.interface_details = dict(role=role, scope=state.scope(), run=str(state.directory), details=details)
    audit = dict(version=POLICY, replaced_features=replaced, shared_values=len(packed['shared_values']),
                 original_structured_bytes=len(encode([slot[3] for slot in original_slots]).encode()),
                 delivered_structured_bytes=len(encode(packed).encode()), pinned_arrays=sorted(pinned),
                 outcomes=outcomes, seconds=time.monotonic() - started, actual_token_savings_measured=False)
    controller.interface_delivery_audit = audit
    return delivered, audit


def read_detail(controller, role, identity, checksum, pointer=None, offset=0, limit=None):
    state = controller.state
    if not enabled(state) or role != state.role():
        raise PermissionError('Context detail is not authorized for this role')
    registry = getattr(controller, 'interface_details', {})
    if registry.get('scope') != state.scope() or registry.get('role') != role:
        controller.snapshot(role)
        registry = getattr(controller, 'interface_details', {})
    record = registry.get('details', {}).get(identity)
    if not record or registry.get('run') != str(state.directory) or record['content_hash'] != checksum:
        raise InterfaceDeliveryError('Unknown or stale interface context reference')
    if not controller.backend.services.base.b_available(state, 'assembly'):
        raise PermissionError('Paired evidence is not available')
    attempt = next((row for row in state.data['attempts'] if row['id'] == record['attempt']), None)
    if not attempt or attempt.get('artifact_hash') != record['artifact_hash']:
        raise InterfaceDeliveryError('Candidate artifact version changed')
    value, source_hash, relative = receipt(state, attempt)
    feature = pointer_value(value, record['pointer'])
    if source_hash != record['source_sha256'] or object_hash(feature) != checksum:
        raise InterfaceDeliveryError('Context source hash changed')
    result = (dict(content=copy.deepcopy(feature), pointer='', offset=0, total=len(feature),
                   returned=len(feature), next_offset=None) if pointer is None and not offset and limit is None
              else page(feature, pointer or '', offset, 24 if limit is None else limit))
    result.update(id=identity, content_hash=checksum, source_sha256=source_hash,
                  page_sha256=object_hash(result['content']), exact_context_page=True,
                  attempt=attempt['id'], historical=state.data.get('current', {}).get('candidates') != attempt['id'],
                  new_evidence=False, geometry_acceptance=False)
    return result
