import copy
import math
import re
from pathlib import Path
import time

from . import diagnostic_delivery as previous
from .interface_delivery import slots, put
from .interface_delivery import pointer_value
from .storage import digest


POLICY = 'diagnostic_evidence_delivery_v2'
MINIMUM_ARRAY_BYTES = 2048
POINT_FIELDS = {'points_mm', 'sample_points', 'ray_origins', 'ray_directions', 'normal_anchors_mm'}
INDEX_FIELDS = {'face_indices', 'wall_faces'}


class DiagnosticReferenceError(previous.DeliveryError):
    def __init__(self, reference):
        super().__init__('Invalid evidence_ref argument; result_hash is not an evidence_ref. '
            'Use the supplied corrected arguments, or omit optional evidence_ref. '
            'Source integrity and role authorization were verified; no geometry verdict.')
        self.arguments = dict(identity=reference['id'], source_sha256=reference['source_sha256'],
            evidence_ref=read_reference(reference))
        if reference.get('program_sha256'):
            self.arguments['program_sha256'] = reference['program_sha256']


INSTRUCTIONS = '''Diagnostic evidence delivery v2 overrides diagnostic full-inlining only. All diagnoses,
measured scalar results, errors, warnings and uncertainty remain evidence, including historical records.
diagnostic_array_index identifies complete numeric arrays retained in the hash-bound original diagnosis;
diagnostic_program_index identifies the exact retained program, not a summary or a substitute implementation.
Unshown arrays are not absent, passed or accepted. Use the supplied read_diagnostic arguments for exact data
or code. Read results are not contracted again. Historical evidence is explicitly marked and cannot certify
a changed mesh. Independent validators still read the complete original files. No role or GT access changes.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), minimum_array_bytes=MINIMUM_ARRAY_BYTES)


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise previous.DeliveryError('Diagnostic evidence delivery requires its exact frozen binding')
    return True


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def points(value, dimensions=(2, 3)):
    return bool(value) and isinstance(value, list) and all(isinstance(row, list)
        and len(row) in dimensions and all(numeric(item) for item in row) for row in value)


def polygon(value):
    if not isinstance(value, dict) or set(value) != {'type', 'coordinates'}:
        return False
    coordinates = value['coordinates']
    if not isinstance(coordinates, list):
        return False
    if value['type'] == 'Polygon':
        return bool(coordinates) and all(points(ring) and len(ring) >= 4 and ring[0] == ring[-1] for ring in coordinates)
    if value['type'] == 'MultiPolygon':
        return bool(coordinates) and all(polygon(dict(type='Polygon', coordinates=part)) for part in coordinates)
    return False


def pointer_part(key):
    return str(key).replace('~', '~0').replace('/', '~1')


def reference_pins(blocks, selective=False):
    whole, paths, programs, measurements = set(), {}, set(), set()

    def prose(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key not in ('identity', 'diagnostic_id', 'id', 'pointer', 'evidence_ids'):
                    prose(child)
        elif isinstance(value, list):
            for child in value:
                prose(child)
        elif isinstance(value, str):
            if not selective:
                whole.update(re.findall(r'\bdiagnostic_[0-9]+\b', value))

    def visit(value):
        if isinstance(value, dict):
            if value.get('exact_diagnostic_page') or value.get('exact_diagnostic_read'):
                return
            identity = value.get('identity', value.get('diagnostic_id'))
            if isinstance(identity, str) and identity.startswith('diagnostic_'):
                if 'pointer' in value:
                    pointer = value['pointer']
                    if not isinstance(pointer, str) or pointer and not pointer.startswith('/'):
                        whole.add(identity)
                    else:
                        paths.setdefault(identity, set()).add(pointer)
                if value.get('include_code') is True:
                    programs.add(identity)
            for key, child in value.items():
                if selective and key in ('history', 'histories', 'transactions', 'recent_role_transactions',
                        'diagnostics_seen', 'review_history', 'diagnostic_history_index', 'diagnostic_read_access'):
                    continue
                if key in ('findings', 'program', 'code', 'methods', 'method_safety_notices'):
                    continue
                if key in ('reuse_diagnostics', 'reuse_programs') and isinstance(child, list):
                    programs.update(item for item in child if isinstance(item, str))
                if (key == 'evidence_ids' or key.endswith('_evidence_ids')) and isinstance(child, list):
                    if not selective:
                        whole.update(item for item in child if isinstance(item, str) and item.startswith('diagnostic_'))
                    if value.get('failure_kind') == 'technical':
                        programs.update(item for item in child if isinstance(item, str) and item.startswith('diagnostic_'))
                if key in ('metric_ids', 'measurement_ids', 'defect_ids', 'metric_id', 'measurement_id', 'defect_id'):
                    measurements.update(item for item in (child if isinstance(child, list) else [child]) if isinstance(item, str))
                if key in ('plan', 'geometry_review', 'recovery_assessment', 'protection', 'unresolved_critical'):
                    prose(child)
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for block in blocks:
        visit(block)
    return whole, paths, programs, measurements


def metadata(state, record, checksum, program_hash):
    return dict(id=record['id'], run=str(state.directory), owner=record['owner'], scope=record.get('scope'),
        historical_scope=record.get('scope') != state.scope(), source_sha256=checksum, program_sha256=program_hash,
        status=record['status'], geometry_basis=copy.deepcopy(record.get('geometry_basis')),
        geometry_acceptance=False)


def read_reference(record):
    return previous.fingerprint({key: value for key, value in record.items() if key != 'historical_scope'})


def project_arrays(value, identity, checksum, program_hash, pinned, fields, measurements=(), reference=None, angular=False):
    def visit(node, pointer='', parent=None, key=None):
        if isinstance(node, dict) and any(isinstance(node.get(name), str) and node[name] in measurements
                for name in ('id', 'metric_id', 'measurement_id', 'defect_id')):
            return copy.deepcopy(node)
        if any(pointer == ref or pointer.startswith(ref + '/') or ref.startswith(pointer + '/') for ref in pinned):
            if pointer in pinned or any(pointer.startswith(ref + '/') for ref in pinned):
                return copy.deepcopy(node)
        known = (key in POINT_FIELDS and points(node, (3,)) or key in INDEX_FIELDS
            and isinstance(node, list) and bool(node) and all(type(item) is int and item >= 0 for item in node)
            or key == 'coordinates' and polygon(parent))
        angular_candidate = angular and key == 'angular_bins'
        if (known or angular_candidate) and len(previous.encode(node).encode()) >= MINIMUM_ARRAY_BYTES:
            index = dict(diagnostic_array_index=True, pointer=pointer, count=len(node),
                content_sha256=previous.fingerprint(node), source_sha256=checksum,
                omitted_from_context_only=True, geometry_acceptance=False,
                read=dict(action='read_diagnostic', arguments=dict(identity=identity, pointer=pointer,
                    offset=0, limit=24, include_code=False, source_sha256=checksum, program_sha256=program_hash,
                    evidence_ref=reference)))
            if angular_candidate:
                from .angular_delivery import project
                projected = project(node, parent, pointer, pinned, measurements, index)
                if projected is not None and len(previous.encode(projected)) < len(previous.encode(node)):
                    fields.append(pointer)
                    return projected
            elif not any(ref.startswith(pointer + '/') for ref in pinned):
                fields.append(pointer)
                return index
        if isinstance(node, dict):
            return {child_key: visit(child, pointer + '/' + pointer_part(child_key), node, child_key)
                for child_key, child in node.items()}
        if isinstance(node, list):
            return [visit(child, pointer + '/' + str(index), node, index) for index, child in enumerate(node)]
        return copy.deepcopy(node)
    return visit(value)


def transform(controller, role, messages):
    state = controller.state
    if not enabled(state):
        return messages, None
    started = time.monotonic()
    positions = slots(messages)
    blocks = [slot[3] for slot in positions]
    from . import evidence_handoff
    selective = evidence_handoff.enabled(state)
    whole, pinned_paths, pinned_programs, measurements = reference_pins(blocks, selective=selective)
    records = {row['id']: row for row in state.data.get('diagnostics', [])}
    outcomes, prepared = {}, {}
    resolved_measurements = set()

    def identifiers(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ('id', 'metric_id', 'measurement_id', 'defect_id') and isinstance(child, str):
                    resolved_measurements.add(child)
                identifiers(child)
        elif isinstance(value, list):
            for child in value:
                identifiers(child)

    if measurements:
        for record in records.values():
            if ((evidence_handoff.authorized(state, role, record) if selective else record.get('owner') == role)
                    and record.get('status') == 'completed'
                    and (not record.get('B_available') or controller.backend.services.base.b_available(state,
                        'assembly' if selective and role == 'global' else role))):
                try:
                    identifiers(previous.source(state, record)[0])
                except (ValueError, OSError):
                    pass
    unresolved_measurements = measurements - resolved_measurements

    def prepare(identity):
        if identity in prepared:
            return prepared[identity]
        prepared[identity] = None
        row = records.get(identity)
        if not row:
            return None
        outcome = outcomes.setdefault(identity, dict(id=identity, programs_indexed=0, findings_replaced=0))
        readable = evidence_handoff.authorized(state, role, row) if selective else row.get('owner') == role and role != 'global'
        if not readable or row.get('status') != 'completed':
            outcome['reason'] = 'no_owned_readable_complete_source'
            return None
        if row.get('B_available') and not controller.backend.services.base.b_available(state,
                'assembly' if selective and role == 'global' else role):
            raise previous.DeliveryError('B-informed diagnostic is not visible to this role')
        try:
            value, checksum = previous.source(state, row)
            program = previous.regular(state.directory, Path('diagnostics') / identity / 'sandbox/program.py')
            program_hash = digest(program)
            if program_hash != row.get('artifact_files', {}).get('program.py'):
                raise previous.DeliveryError('Diagnostic program hash changed')
            code = program.read_text()
        except (ValueError, OSError) as error:
            outcome['reason'] = 'unverified_source_retained: ' + str(error)
            return None
        fields = []
        pinned = pinned_paths.get(identity, set())
        if unresolved_measurements:
            whole.add(identity)
            outcome['reference_warning'] = 'unresolved_named_measurements_retained_complete_findings'
        try:
            for pointer in pinned:
                pointer_value(value, pointer)
        except ValueError:
            whole.add(identity)
            outcome['reference_warning'] = 'unresolved_pointer_retained_complete_findings'
        binding_record = evidence_handoff.read_metadata(state, role, row, metadata(state, row, checksum, program_hash))
        from .angular_delivery import enabled as angular_enabled
        projected = copy.deepcopy(value) if identity in whole else project_arrays(
            value, identity, checksum, program_hash, pinned, fields, measurements, read_reference(binding_record),
            angular=angular_enabled(state))
        outcome.update(reason='referenced_whole_diagnostic_retained' if identity in whole
            else 'recognized_numeric_details_only' if fields else 'unrecognized_or_small_findings_retained',
            indexed_fields=fields, source_bytes=len(previous.encode(value).encode()),
            historical_scope=row.get('scope') != state.scope())
        prepared[identity] = row, value, projected, code, binding_record, outcome
        return prepared[identity]

    def visit(node, explicit=False):
        if isinstance(node, dict):
            if node.get('exact_diagnostic_page') or node.get('exact_context_page') or node.get('exact_diagnostic_read'):
                return copy.deepcopy(node)
            if node.get('action') in ('read_diagnostic', 'read_method', 'retrieve_methods', 'confirm_method_applicability'):
                return copy.deepcopy(node)
            identity = node.get('id')
            source = prepare(identity) if isinstance(identity, str) and identity in records and 'findings' in node else None
            result = {key: copy.deepcopy(child) if key in ('methods', 'method_safety_notices', 'program', 'code')
                else visit(child) for key, child in node.items()}
            if source:
                record, value, projected, code, binding_record, outcome = source
                if node.get('findings') == value and projected != value:
                    result['findings'] = copy.deepcopy(projected)
                    outcome['findings_replaced'] += 1
                elif node.get('findings') != value:
                    outcome['findings_reason'] = 'different_or_preprojected_findings_retained'
                if node.get('program') == code and identity not in pinned_programs:
                    result['program'] = dict(diagnostic_program_index=True, bytes=len(code.encode()),
                        sha256=binding_record['program_sha256'], read=dict(action='read_diagnostic', arguments=dict(
                            identity=identity, include_code=True, source_sha256=binding_record['source_sha256'],
                            program_sha256=binding_record['program_sha256'], evidence_ref=read_reference(binding_record))))
                    outcome['programs_indexed'] += 1
                if result != node:
                    result['diagnostic_source'] = binding_record
            return result
        if isinstance(node, list):
            return [visit(child) for child in node]
        return copy.deepcopy(node)

    output = copy.deepcopy(messages)
    before, after = 0, 0
    for position in positions:
        value = visit(position[3])
        before += len(previous.encode(position[3]).encode())
        after += len(previous.encode(value).encode())
        if value != position[3]:
            put(output, position, value)
    applied = after + len(INSTRUCTIONS.encode()) < before
    if applied:
        output[0]['content'] += '\n' + INSTRUCTIONS
    else:
        output = messages
    return output, dict(version=POLICY, applied=applied, before_structured_bytes=before,
        after_structured_bytes=after if applied else before, outcomes=list(outcomes.values()),
        seconds=time.monotonic() - started, model_requests=0, actual_token_savings_measured=False)


def verify_read(backend, role, identity, source_sha256=None, program_sha256=None, evidence_ref=None):
    from . import evidence_handoff
    record, directory, hashes = evidence_handoff.trial(backend, role, identity)
    if directory is None:
        raise previous.DeliveryError('Diagnostic source missing; no substitute from another run')
    if source_sha256 is not None and hashes.get('work/diagnosis.json') != source_sha256:
        raise previous.DeliveryError('Stale diagnostic source reference')
    if program_sha256 is not None and hashes.get('program.py') != program_sha256:
        raise previous.DeliveryError('Stale diagnostic program reference')
    value, checksum = previous.source(backend.state, record)
    if previous.trusted_builtin(record):
        result = evidence_handoff.read_metadata(backend.state, role, record,
            metadata(backend.state, record, checksum, None))
        if evidence_ref is not None and evidence_ref != read_reference(result):
            raise DiagnosticReferenceError(result)
        return result
    program = previous.regular(backend.state.directory, Path('diagnostics') / identity / 'sandbox/program.py')
    if digest(program) != hashes.get('program.py'):
        raise previous.DeliveryError('Diagnostic program changed')
    result = evidence_handoff.read_metadata(backend.state, role, record,
        metadata(backend.state, record, checksum, digest(program)))
    if evidence_ref is not None and evidence_ref != read_reference(result):
        raise DiagnosticReferenceError(result)
    return result
