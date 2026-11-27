import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time

from .storage import digest, object_hash


POLICY = 'diagnostic_delivery_v1'
MINIMUM_BYTES = 16000
INSTRUCTIONS = '''Diagnostic delivery v1 overrides only the full diagnostic inlining requirement.
A diagnostic_detail_index is a display index, NOT a complete measurement list or an acceptance verdict.
All original diagnostic data remain in the hash-bound file. Use the supplied read_diagnostic pointer,
offset and limit for exact records. Listed retained records are complete; unshown records are NOT absent
or accepted. Explicitly read pages remain exact. Current references, failures and limitations must still
be considered. No role permission, geometry threshold, evidence validity or review rule is changed.'''


class DeliveryError(ValueError):
    pass


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), minimum_bytes=MINIMUM_BYTES)


def enabled(state):
    if POLICY not in state.spec:
        return False
    if state.spec[POLICY] != binding():
        raise DeliveryError('Diagnostic delivery requires its exact frozen binding')
    return True


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise DeliveryError('Duplicate diagnostic JSON key')
        result[key] = value
    return result


def invalid_number(value):
    raise DeliveryError('Non-finite diagnostic number: ' + value)


def load_json(text):
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_number)


def regular(root, relative):
    root, relative = Path(root).absolute(), Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise DeliveryError('Diagnostic path must stay in this run')
    path = root / relative
    if (not path.is_file() or not path.resolve().is_relative_to(root.resolve())
            or any(parent.is_symlink() for parent in (path, *path.parents))):
        raise DeliveryError('Diagnostic file is missing, linked or outside this run')
    return path


def source(state, record):
    identity = record['id']
    if not isinstance(identity, str) or Path(identity).name != identity or identity in ('.', '..'):
        raise DeliveryError('Invalid diagnostic identity')
    if trusted_builtin(record):
        return builtin_source(state, record)
    path = regular(state.directory, Path('diagnostics') / identity / 'sandbox/work/diagnosis.json')
    checksum = digest(path)
    if record.get('artifact_files', {}).get('work/diagnosis.json') != checksum:
        raise DeliveryError('Diagnostic source does not match its artifact binding')
    detail = record.get('findings', {}).get('_diagnostic_detail')
    if detail is not None and (detail.get('path') != 'work/diagnosis.json' or detail.get('sha256') != checksum):
        raise DeliveryError('Diagnostic detail binding changed')
    value = load_json(path.read_text())
    if not isinstance(value, dict):
        raise DeliveryError('Diagnostic source must be an object')
    return value, checksum


def trusted_builtin(record):
    return bool(record.get('dependency_basis') or record.get('assembly_bundle_basis'))


def builtin_source(state, record):
    basis = record.get('dependency_basis') or record.get('assembly_bundle_basis')
    partner = basis.get('kind') == 'trusted_B_local_inspection'
    if record.get('dependency_basis') and not partner:
        raise DeliveryError('Unknown trusted diagnostic dependency kind')
    if record.get('status') != 'completed' or not record.get('independently_verified'):
        raise DeliveryError('Trusted diagnostic must be completed and independently measured')
    root = Path(record['root'])
    boundary = Path(state.directory) / 'diagnostics' / record['id']
    if not root.is_absolute() or root != root.resolve() or not root.is_relative_to(boundary):
        raise DeliveryError('Trusted diagnostic source must stay in its own run and identity')
    artifacts = record.get('dependency_artifacts') if partner else record.get('assembly_bundle_artifacts')
    filename = 'B_diagnosis.json' if partner else 'diagnosis.json'
    if not artifacts or filename not in artifacts:
        raise DeliveryError('Trusted diagnostic has no bound findings file')
    for name, checksum in artifacts.items():
        path = regular(root, name)
        if digest(path) != checksum:
            raise DeliveryError('Trusted diagnostic artifact changed: ' + name)
    value = load_json((root / filename).read_text())
    if value != record.get('findings') or object_hash(value) != record.get('result_hash'):
        raise DeliveryError('Trusted diagnostic findings changed')
    return value, artifacts[filename]


def standard_source():
    import review_diagnostics_v1
    return Path(review_diagnostics_v1.__file__).read_text().split('\ndef program(')[0]


def metric_limits():
    from .candidate_review import KINDS
    return KINDS


def standard_request(state, record, value):
    if value.get('version') != 'review_diagnostics_v1' or value.get('automatic_acceptance') is not False:
        return None
    trusted = standard_source()
    if value.get('code_sha256') != hashlib.sha256(trusted.encode()).hexdigest():
        return None
    path = regular(state.directory, Path('diagnostics') / record['id'] / 'sandbox/program.py')
    if digest(path) != record.get('artifact_files', {}).get('program.py'):
        raise DeliveryError('Diagnostic program changed')
    text = path.read_text()
    prefix = trusted + '\nexecute_request('
    if not text.startswith(prefix) or not text.endswith(')\n'):
        return None
    try:
        request = ast.literal_eval(text[len(prefix):-2])
    except (ValueError, SyntaxError):
        return None
    if (not isinstance(request, dict) or request.get('question') != value.get('question')
            or request.get('code_sha256') != value['code_sha256']):
        return None
    return request


def alert(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ('warnings', 'warning', 'failure', 'exception', 'uncertainty', 'unresolved_critical') and child:
                return True
            if key == 'error' and isinstance(child, str) and child:
                return True
            if key in ('passed', 'hard_pass', 'finite', 'watertight', 'winding_consistent', 'closed') and child is False:
                return True
            if key == 'status' and child not in ('measured', 'completed', 'passed', 'pass', 'accepted'):
                return True
            if alert(child):
                return True
    elif isinstance(value, list):
        return any(alert(child) for child in value)
    return False


def references(blocks):
    result = dict(metrics=set(), measurements=set(), defects=set(), diagnostics=set(), words=set())
    fields = dict(metric_ids='metrics', metric_id='metrics', measurement_ids='measurements',
                  measurement_id='measurements', defect_ids='defects', defect_id='defects',
                  evidence_ids='diagnostics', diagnostic_id='diagnostics')

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ('findings', 'geometry_metrics', 'program', 'code', 'methods', 'method_safety_notices'):
                    continue
                if key == 'content' and value.get('exact_diagnostic_page'):
                    continue
                if key in fields:
                    entries = child if isinstance(child, list) else [child]
                    if any(not isinstance(entry, str) for entry in entries):
                        raise DeliveryError('Malformed diagnostic reference')
                    result[fields[key]].update(entries)
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str):
            result['words'].update(re.findall(r'[A-Za-z0-9_.:-]+', value))

    for block in blocks:
        visit(block)
    return result


def detail_index(record, checksum, pointer, values, retained):
    support, contexts = {}, {}
    for value in values:
        if isinstance(value, dict):
            context = {key: value[key] for key in ('kind', 'units', 'source_mesh_sha256', 'defect_id') if key in value}
            if context:
                contexts.setdefault(fingerprint(context), context)
        if isinstance(value, dict) and isinstance(value.get('support'), dict):
            common = {key: child for key, child in value['support'].items()
                      if key not in ('samples', 'contour_index', 'plane_offset')}
            support.setdefault(fingerprint(common), common)
    return dict(format='diagnostic_detail_index', diagnostic_id=record['id'], source_sha256=checksum,
        pointer=pointer, total=len(values), record_ids=[value['id'] for value in values] if all(
            isinstance(value, dict) and 'id' in value for value in values) else None,
        fields=sorted({key for value in values if isinstance(value, dict) for key in value}),
        support_definitions=list(support.values()), record_contexts=list(contexts.values()),
        retained=[dict(index=index, value=copy.deepcopy(values[index])) for index in sorted(retained)],
        omitted_count=len(values) - len(retained), omitted_from_context_only=True,
        unshown_records_accepted=False, geometry_acceptance=False,
        read=dict(action='read_diagnostic', arguments=dict(identity=record['id'], pointer=pointer,
                  offset=0, limit=24, include_code=False)))


def project(state, record, value, checksum, refs):
    request = standard_request(state, record, value)
    if request is None:
        return None, 'unsupported_diagnostic_program'
    metrics, measurements = value.get('geometry_metrics'), value.get('measurements')
    if not isinstance(metrics, list) or not isinstance(measurements, list):
        return None, 'unsupported_structure'
    checks = request.get('measurements', [])
    if not isinstance(checks, list) or any(not isinstance(check, dict) for check in checks):
        return None, 'unsupported_request_structure'
    if record.get('owner') == 'mm' and any(check.get('kind') != 'color_regions' for check in checks):
        return None, 'unsupported_role_measurements'
    if len(checks) != len(measurements) or any(not isinstance(row, dict) for row in metrics + measurements + checks):
        return None, 'unsupported_structure'
    identifiers = [row.get('id') for row in metrics]
    if any(not isinstance(identity, str) for identity in identifiers) or len(set(identifiers)) != len(identifiers):
        return None, 'ambiguous_metric_identity'
    if refs['metrics'] - set(identifiers) or refs['measurements'] - {row.get('id') for row in measurements}:
        return None, 'unresolved_reference'
    selected = refs['metrics'] | (refs['words'] & set(identifiers))
    selected_measurements = refs['measurements'] | (refs['words'] & {row.get('id') for row in measurements})
    if record['id'] in refs['diagnostics'] and not (selected or selected_measurements):
        return None, 'whole_diagnostic_referenced'
    limits = metric_limits()
    retained = set()
    linked = {}
    sections = []
    for position, (measurement, check) in enumerate(zip(measurements, checks)):
        if measurement.get('id') != check.get('id') or measurement.get('kind') != check.get('kind'):
            return None, 'measurement_request_mismatch'
        if measurement.get('kind') != 'sections':
            continue
        result = measurement.get('result', {})
        rows = result.get('sections')
        if (not isinstance(rows, list) or len(rows) != len(check.get('offsets', []))
                or set(result) - {'sections', 'acceptance', 'limitation', 'warnings', 'status'}):
            return None, 'unsupported_section_structure'
        for section_index, section in enumerate(rows):
            if (not isinstance(section, dict) or section.get('offset') != check['offsets'][section_index]
                    or set(section) - {'offset', 'contour_count', 'contours', 'warnings', 'status'}):
                return None, 'unsupported_section_structure'
            contours = section.get('contours')
            if not isinstance(contours, list) or section.get('contour_count') != len(contours):
                return None, 'unsupported_contour_structure'
            if any(not isinstance(contour, dict) or set(contour) - {'samples', 'closed', 'bounds', 'warnings', 'status'}
                   or type(contour.get('samples')) is not int or contour['samples'] < 1
                   or type(contour.get('closed')) is not bool
                   for contour in contours):
                return None, 'unsupported_contour_structure'
            keep = set(range(len(contours))) if (measurement['id'] in selected_measurements
                or check.get('defect_id') or alert({key: child for key, child in section.items() if key != 'contours'})
                or alert({key: child for key, child in measurement.items() if key != 'result'})
                or alert({key: child for key, child in result.items() if key != 'sections'})) else {
                    index for index, contour in enumerate(contours) if alert(contour)}
            sections.append((position, section_index, contours, keep))
            for contour_index in range(len(contours)):
                linked[f"{measurement['id']}_{section_index}_{contour_index}"] = (check, section, contour_index, keep)
    allowed = {'id', 'kind', 'defect_id', 'source_mesh_sha256', 'error', 'reference_length', 'units', 'support',
               'warnings', 'warning', 'status', 'passed', 'hard_pass'}
    for index, metric in enumerate(metrics):
        identity = metric['id']
        if identity not in linked or set(metric) - allowed:
            retained.add(index)
            if identity in linked:
                linked[identity][3].add(linked[identity][2])
            continue
        check, section, contour_index, keep = linked[identity]
        support = metric.get('support')
        error, length = metric.get('error'), metric.get('reference_length')
        if (metric.get('kind') != 'circle' or metric.get('source_mesh_sha256') != value.get('source_mesh_sha256')
                or metric.get('units') != 'native' or not isinstance(support, dict)
                or type(support.get('samples')) is not int or support['samples'] <= 0
                or support.get('contour_index') != contour_index or support.get('plane_offset') != section['offset']
                or set(support) - {'samples', 'plane_normal', 'plane_offset', 'statistic', 'contour_index', 'limitation'}
                or type(error) not in (int, float) or type(length) not in (int, float)
                or not math.isfinite(error) or not math.isfinite(length) or error < 0 or length <= 0):
            return None, 'unsupported_metric_structure'
        if (identity in selected or metric.get('defect_id') or alert(metric) or contour_index in keep
                or error / length > limits['circle'] + 1e-9):
            retained.add(index)
            keep.add(contour_index)
    output = copy.deepcopy(value)
    if len(retained) < len(metrics):
        output['geometry_metrics'] = detail_index(record, checksum, '/geometry_metrics', metrics, retained)
    for position, section_index, contours, keep in sections:
        if len(keep) < len(contours):
            pointer = f'/measurements/{position}/result/sections/{section_index}/contours'
            output['measurements'][position]['result']['sections'][section_index]['contours'] = detail_index(
                record, checksum, pointer, contours, keep)
    return output, 'indexed_standard_sections'


def structured(text):
    try:
        return '', load_json(text)
    except (ValueError, TypeError):
        prefix, separator, body = text.partition('\n')
        if separator:
            try:
                return prefix + separator, load_json(body)
            except ValueError:
                pass
    return None


def transform(controller, role, messages):
    state = controller.state
    if not enabled(state):
        return messages, None
    started = time.perf_counter()
    slots = []
    for message_index, message in enumerate(messages):
        if message.get('role') != 'user':
            continue
        content = message.get('content')
        items = [(None, content)] if isinstance(content, str) else [(index, item['text'])
            for index, item in enumerate(content or []) if item.get('type') in ('text', 'input_text')]
        for item_index, text in items:
            parsed = structured(text)
            if parsed is not None:
                slots.append((message_index, item_index, text, *parsed))
    blocks = [slot[4] for slot in slots]
    try:
        refs = references(blocks)
    except DeliveryError:
        return messages, dict(applied=False, reason='unresolved_reference', seconds=time.perf_counter() - started)
    records = {row['id']: row for row in state.data.get('diagnostics', [])}
    visible = set()

    def collect(value):
        if isinstance(value, dict):
            if isinstance(value.get('id'), str) and value['id'] in records and 'findings' in value:
                visible.add(value['id'])
            for key, child in value.items():
                if key not in ('methods', 'method_safety_notices', 'program', 'code', 'findings'):
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for block in blocks:
        collect(block)
    replacements, outcomes, prepared = {}, [], {}
    known_metrics, known_measurements = set(), set()

    def identifiers(value, field):
        rows = value.get(field, [])
        return {row['id'] for row in rows if isinstance(row, dict) and isinstance(row.get('id'), str)} if isinstance(rows, list) else set()

    for identity in sorted(visible):
        record = records[identity]
        outcome = dict(id=identity, replaced_occurrences=0)
        outcomes.append(outcome)
        if role == 'global' or record.get('owner') != role or record.get('status') != 'completed':
            outcome['reason'] = 'not_owned_readable_completed_diagnostic'
            continue
        if record.get('scope') != state.scope():
            outcome['reason'] = 'historical_scope_retained'
            continue
        if record.get('B_available') and not controller.backend.services.base.b_available(state, role):
            raise PermissionError('B-informed diagnostic is not visible to this role')
        findings = record.get('findings', {})
        known_metrics.update(identifiers(findings, 'geometry_metrics'))
        known_measurements.update(identifiers(findings, 'measurements'))
        if '_diagnostic_detail' not in findings and len(encode(findings).encode()) <= MINIMUM_BYTES:
            outcome['reason'] = 'small_diagnostic_unchanged'
            continue
        value, checksum = source(state, record)
        known_metrics.update(identifiers(value, 'geometry_metrics'))
        known_measurements.update(identifiers(value, 'measurements'))
        outcome['source_bytes'] = len(encode(value).encode())
        if outcome['source_bytes'] <= MINIMUM_BYTES:
            outcome['reason'] = 'small_diagnostic_unchanged'
            continue
        prepared[identity] = record, value, checksum, outcome
    for identity, (record, value, checksum, outcome) in prepared.items():
        local_refs = dict(refs,
            metrics=(refs['metrics'] & identifiers(value, 'geometry_metrics')) | (refs['metrics'] - known_metrics),
            measurements=(refs['measurements'] & identifiers(value, 'measurements')) | (refs['measurements'] - known_measurements))
        projected, reason = project(state, record, value, checksum, local_refs)
        outcome['reason'] = reason
        if projected is None:
            continue
        outcome['projected_bytes'] = len(encode(projected).encode())
        if outcome['projected_bytes'] >= outcome['source_bytes']:
            outcome['reason'] = 'no_size_benefit'
            continue
        replacements[identity] = (fingerprint(value), fingerprint(record.get('findings')), projected, outcome)

    def visit(value):
        if isinstance(value, dict):
            if value.get('exact_diagnostic_read'):
                return copy.deepcopy(value)
            result = {}
            replacement = replacements.get(value.get('id')) if isinstance(value.get('id'), str) else None
            for key, child in value.items():
                if key in ('methods', 'method_safety_notices', 'program', 'code') or (
                        key == 'content' and value.get('exact_diagnostic_page')):
                    result[key] = copy.deepcopy(child)
                elif key == 'findings' and replacement and fingerprint(child) in replacement[:2]:
                    result[key] = copy.deepcopy(replacement[2])
                    replacement[3]['replaced_occurrences'] += 1
                else:
                    result[key] = visit(child)
            return result
        if isinstance(value, list):
            return [visit(child) for child in value]
        return value

    output = copy.deepcopy(messages)
    before = after = 0
    for message_index, item_index, text, prefix, block in slots:
        changed = visit(block)
        replacement_text = prefix + encode(changed) if changed != block else text
        before += len(text.encode())
        after += len(replacement_text.encode())
        if item_index is None:
            output[message_index]['content'] = replacement_text
        else:
            output[message_index]['content'][item_index]['text'] = replacement_text
    applied = any(row['replaced_occurrences'] for row in outcomes)
    if applied and after + len(INSTRUCTIONS.encode()) >= before:
        return messages, dict(applied=False, reason='no_request_size_benefit', outcomes=outcomes,
            before_user_bytes=before, after_user_bytes=before, seconds=time.perf_counter() - started)
    if applied:
        if not output or output[0].get('role') != 'system' or not isinstance(output[0].get('content'), str):
            raise DeliveryError('Diagnostic delivery requires the existing system message')
        output[0]['content'] += '\n' + INSTRUCTIONS
    return output, dict(applied=applied, outcomes=outcomes, before_user_bytes=before,
        after_user_bytes=after, added_instruction_bytes=len(('\n' + INSTRUCTIONS).encode()) if applied else 0,
        model_requests=0, token_savings_measured=False, seconds=time.perf_counter() - started)


def exact_detail(backend, role, identity, pointer, offset=0, limit=24):
    if not isinstance(pointer, str) or pointer and not pointer.startswith('/'):
        raise DeliveryError('Use an exact JSON pointer')
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 48:
        raise DeliveryError('Invalid diagnostic pagination')
    from .evidence_handoff import trial
    record, directory, hashes = trial(backend, role, identity)
    if directory is None:
        raise DeliveryError('Diagnostic detail is missing; never substitute another run')
    path = regular(backend.state.directory, Path(directory).relative_to(Path(backend.state.directory)) / 'work/diagnosis.json')
    checksum = digest(path)
    if hashes.get('work/diagnosis.json') != checksum:
        raise DeliveryError('Diagnostic detail changed')
    value = load_json(path.read_text())
    try:
        for part in pointer.split('/')[1:] if pointer else []:
            if re.search(r'~(?![01])', part):
                raise DeliveryError('Invalid JSON pointer escaping')
            part = part.replace('~1', '/').replace('~0', '~')
            if isinstance(value, list):
                if not re.fullmatch(r'0|[1-9][0-9]*', part):
                    raise DeliveryError('Invalid array pointer index')
                value = value[int(part)]
            else:
                value = value[part]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise DeliveryError('Unknown or invalid diagnostic pointer') from error
    total = len(value) if isinstance(value, (list, dict, str)) else None
    if isinstance(value, (list, str)):
        content = value[offset:offset + limit]
    elif isinstance(value, dict):
        content = dict(list(value.items())[offset:offset + limit])
    else:
        if offset:
            raise DeliveryError('Scalar diagnostic values have no offset')
        content = value
    returned = len(content) if isinstance(content, (list, dict, str)) else 1
    return dict(id=identity, pointer=pointer, offset=offset, total=total, returned=returned,
        content=content, sha256=checksum, source_sha256=checksum, exact_diagnostic_page=True,
        content_sha256=fingerprint(content), new_evidence=False, new_information=False,
        geometry_acceptance=False, next_offset=offset + returned if total is not None and offset + returned < total else None)


def page_identity(key, result, object_hash):
    if not result.get('exact_diagnostic_page'):
        return key
    return object_hash([key, result['source_sha256'], result['pointer'], result['offset'], result['content_sha256']])


if __name__ == '__main__':
    print(json.dumps({POLICY: binding()}, ensure_ascii=False, indent=2))
