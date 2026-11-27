import copy
from pathlib import Path

from .schema import OWNERS
from .storage import digest, object_hash

POLICY = 'authorized_recovery_dispatch_v1'


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    value = state.spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Recovery dispatch requires its exact frozen binding')
    return True


def capture(state):
    from . import recovery
    if not enabled(state):
        return
    store = recovery.data(state)
    credit = store.get('generation_credit')
    if not credit:
        return
    record = next(row for row in store['recoveries'] if row['id'] == credit['recovery_id'])
    source = state.latest(credit['stage'])
    if not source or source['status'] != 'invalidated':
        raise ValueError('Recovery dispatch requires the retained invalidated source')
    owner = OWNERS[credit['stage']]
    evidence = {}
    for identity in record['assessment']['evidence_ids']:
        attempt = next((row for row in state.data['attempts'] if row['id'] == identity), None)
        diagnostic = next((row for row in state.data['diagnostics'] if row['id'] == identity), None)
        if attempt and OWNERS[attempt['stage']] == owner:
            evidence[identity] = dict(kind='attempt', artifact_hash=attempt.get('artifact_hash'),
                files=copy.deepcopy(attempt.get('files', {})))
        elif diagnostic and diagnostic.get('owner') == owner and not diagnostic.get('B_available'):
            evidence[identity] = dict(kind='diagnostic', result_hash=diagnostic['result_hash'],
                files=copy.deepcopy(diagnostic.get('artifact_files', {})))
    credit['dispatch'] = dict(run=str(state.directory.resolve()), source=source['id'],
        source_hash=source.get('artifact_hash'), dependencies=copy.deepcopy(source['dependencies']),
        issue_id=record['issue_id'], authorization_hash=object_hash(record), evidence=evidence)


def grant(state, role, stage=None, verify_files=False):
    from . import recovery
    if not enabled(state):
        return None
    store = recovery.data(state)
    credit = store.get('generation_credit')
    if not credit or OWNERS[credit['stage']] != role or stage is not None and stage != credit['stage']:
        return None
    value = credit.get('dispatch')
    if not value:
        raise ValueError('Legacy recovery credit requires an audited dispatch migration')
    record = next((row for row in store['recoveries'] if row['id'] == credit['recovery_id']), None)
    source = state.latest(credit['stage'])
    if (value['run'] != str(state.directory.resolve()) or not record
            or value['authorization_hash'] != object_hash(record)
            or not source or source['id'] != value['source'] or source['status'] != 'invalidated'
            or source.get('artifact_hash') != value['source_hash']
            or source['dependencies'] != value['dependencies']
            or any(state.data['current'].get(name) != identity for name, identity in value['dependencies'].items())
            or (recovery.active_issue(state) or {}).get('id') != value['issue_id']):
        raise ValueError('Recovery dispatch source, dependency or authorization changed')
    for identity, expected in value['evidence'].items():
        if expected['kind'] == 'attempt':
            row = next(item for item in state.data['attempts'] if item['id'] == identity)
            valid = row.get('artifact_hash') == expected['artifact_hash'] and row.get('files', {}) == expected['files']
            root = state.directory / 'attempts' / identity / 'workspace/cases' / state.spec['case_id']
        else:
            row = next(item for item in state.data['diagnostics'] if item['id'] == identity)
            valid = (row.get('result_hash') == expected['result_hash'] and row.get('status') == 'completed'
                and row.get('artifact_files', {}) == expected['files'])
            root = state.directory / 'diagnostics' / identity / 'sandbox'
        if not valid:
            raise ValueError('Recovery authorization evidence changed: ' + identity)
        if verify_files:
            for name, checksum in expected['files'].items():
                path = root / name
                if not path.resolve().is_relative_to(root.resolve()) or digest(path) != checksum:
                    raise ValueError('Recovery authorization file changed: ' + identity + '/' + name)
    return dict(credit=credit, record=record, binding=value)


def assessment(state, role, action, arguments):
    if action not in ('execute_stage', 'execute_known') or arguments.get('operation') == 'reinspect':
        return None
    current = grant(state, role, arguments.get('stage'), verify_files=True)
    if not current:
        return None
    supplied = arguments.get('recovery_assessment')
    authorized = current['record']['assessment']
    if supplied is not None:
        if (supplied.get('issue_id') not in ('current', current['binding']['issue_id'])
                or supplied.get('responsible_stage') != current['credit']['stage']
                or supplied.get('failure_kind') != authorized['failure_kind']):
            raise ValueError('First replacement must retain its authorized recovery issue and responsibility')
        references = supplied.get('evidence_ids')
        if (not isinstance(references, list) or any(not isinstance(item, str) for item in references)
                or len(set(references)) != len(references)
                or not set(references).issubset(current['binding']['evidence'])):
            raise PermissionError('Replacement references must belong to its role-bound authorization')
    return copy.deepcopy(authorized)


def context(state, role):
    current = grant(state, role)
    if not current:
        return None
    return dict(stage=current['credit']['stage'], recovery_id=current['credit']['recovery_id'],
        source=current['binding']['source'], issue_id=current['binding']['issue_id'],
        historical_evidence_ids=list(current['binding']['evidence']),
        instruction='Global already authorized this first replacement. Submit the changed rework plan and execute; '
        'omit recovery_assessment rather than re-proving invalidated evidence. These references explain the prior '
        'decision, not measurements of a new mesh. No additional recovery charge; fresh inspection and review required.')


def consume(state, role, stage, operation, identity):
    technical = technical_retry(state, stage, operation)
    if technical:
        store = state.data['workflow'][POLICY]
        store.setdefault('technical_dispatches', []).append(dict(attempt=identity, grant=copy.deepcopy(technical)))
        store.pop('technical_retry', None)
    if operation == 'reinspect':
        return
    current = grant(state, role, stage)
    if current:
        from . import recovery
        store = recovery.data(state)
        store.setdefault('replacement_dispatches', []).append(dict(attempt=identity,
            recovery_id=current['credit']['recovery_id'], binding=copy.deepcopy(current['binding'])))
        store['generation_credit'] = None


def technical_retry(state, stage, operation):
    if not enabled(state):
        return None
    grant = state.data.get('workflow', {}).get(POLICY, {}).get('technical_retry')
    if not grant or grant['stage'] != stage or grant['operation'] != operation:
        return None
    source = state.latest(stage)
    if (grant['run'] != str(state.directory.resolve()) or not source or source['id'] != grant['source']
            or source.get('artifact_hash') != grant['artifact_hash'] or source.get('files') != grant['files']
            or source.get('status') != 'technical_blocked'
            or object_hash(source.get('receipt')) != grant['receipt_hash']
            or object_hash(source.get('solid_preparation_proposal')) != grant['proposal_hash']
            or source.get('dependencies') != grant['dependencies']
            or any(state.data['current'].get(name) != identity for name, identity in grant['dependencies'].items())
            or grant['policy'] != binding()):
        raise ValueError('Operator technical retry source or binding changed')
    if grant.get('code_correction') is not None:
        technical_code_hash(state, grant)
    return grant


def technical_code_hash(state, authorization):
    source = state.latest('solid')
    original = source['solid_preparation_proposal']
    correction = authorization.get('code_correction')
    if correction is None:
        return original['code_sha256']
    from .storage import read
    proof = Path(correction['proof'])
    if (not proof.is_absolute() or proof.resolve() != proof or not proof.is_file()
            or digest(proof) != correction['proof_sha256']):
        raise ValueError('Operator code correction proof changed')
    record = read(proof)
    if (authorization['stage'] != 'solid' or authorization['operation'] != 'novel'
            or original.get('repair_source') or original.get('route') != 'authored'
            or record.get('passed') is not True or record.get('geometry_accepted') is not False
            or record.get('run') != str(state.directory.resolve())
            or record.get('failed_attempt') != source['id']
            or record.get('artifact_hash') != source['artifact_hash']
            or record.get('original_code_hash') != original['code_sha256']
            or record.get('dependencies') != source['dependencies']):
        raise ValueError('Operator code correction does not bind this failed source')
    code_path = Path(record['corrected_code'])
    if (not code_path.is_absolute() or code_path.resolve() != code_path or not code_path.is_file()
            or digest(code_path) != record['corrected_code_sha256']):
        raise ValueError('Operator corrected program changed')
    checksum = object_hash(code_path.read_text().rstrip('\n'))
    if checksum != record['corrected_code_hash'] or checksum == original['code_sha256']:
        raise ValueError('Operator corrected code identity is invalid')
    return checksum


def authorize_technical(state, stage, operation, **audit):
    source = state.latest(stage)
    if source['status'] != 'technical_blocked':
        raise ValueError('Only operator-verified technical failures receive a retry')
    references = (source.get('solid_preparation_proposal') or {}).get('evidence_ids', [])
    records = {}
    for identity in references:
        attempt = next((row for row in state.data['attempts'] if row['id'] == identity), None)
        diagnostic = next((row for row in state.data['diagnostics'] if row['id'] == identity), None)
        if attempt and attempt.get('owner') == OWNERS[stage]:
            records[identity] = dict(kind='attempt', hash=attempt.get('artifact_hash'), files=attempt.get('files', {}))
        elif diagnostic and diagnostic.get('owner') == OWNERS[stage] and not diagnostic.get('B_available'):
            records[identity] = dict(kind='diagnostic', hash=diagnostic.get('result_hash'), files=diagnostic.get('artifact_files', {}))
        else:
            raise PermissionError('Technical retry cannot borrow another role evidence')
    return dict(run=str(state.directory.resolve()), stage=stage, operation=operation, source=source['id'],
        artifact_hash=source['artifact_hash'], files=copy.deepcopy(source['files']),
        receipt_hash=object_hash(source['receipt']), proposal_hash=object_hash(source.get('solid_preparation_proposal')),
        dependencies=copy.deepcopy(source['dependencies']), evidence=copy.deepcopy(records), policy=binding(), **audit)


def preparation_evidence(state, proposal, operation='default'):
    if not enabled(state):
        return False
    technical = technical_retry(state, 'solid', operation)
    if technical:
        original = state.latest('solid')['solid_preparation_proposal']
        if operation == 'novel':
            source_choice = 'current_solid' if original.get('repair_source') else 'cleanup'
            if (original.get('route') != 'authored' or not original.get('code_sha256')
                    or proposal.get('code_sha256') != technical_code_hash(state, technical)
                    or proposal.get('solid_source') != source_choice):
                return False
        else:
            keys = ('route', 'source_sha256', 'region', 'welds', 'remove_duplicate_faces', 'add_boundary_faces')
            if any(proposal.get(key) != original.get(key) for key in keys):
                return False
        records = technical['evidence']
        if not set(proposal['evidence_ids']).issubset(records):
            return False
        for identity in proposal['evidence_ids']:
            expected = records[identity]
            if expected['kind'] == 'attempt':
                row = next(row for row in state.data['attempts'] if row['id'] == identity)
                valid = row.get('artifact_hash') == expected['hash'] and row.get('files') == expected['files']
                root = state.directory / 'attempts' / identity / 'workspace/cases' / state.spec['case_id']
            else:
                row = next(row for row in state.data['diagnostics'] if row['id'] == identity)
                valid = row.get('result_hash') == expected['hash'] and row.get('artifact_files') == expected['files']
                root = state.directory / 'diagnostics' / identity / 'sandbox'
            if not valid or any(not (root / name).resolve().is_relative_to(root.resolve())
                    or digest(root / name) != checksum for name, checksum in expected['files'].items()):
                raise ValueError('Technical preparation historical evidence changed: ' + identity)
        return True
    replacement = grant(state, 'trellis', 'solid', verify_files=True)
    if replacement:
        from task_card import evidence
        return set(proposal['evidence_ids']).issubset(set(evidence(state)) | set(replacement['binding']['evidence']))
    return False


def inspection_option(state, stage):
    grant = technical_retry(state, stage, 'reinspect')
    if not grant:
        return dict(available=False)
    root = state.directory / 'attempts' / grant['source'] / 'workspace/cases' / state.spec['case_id']
    from .storage import read
    if read(root / 'worker_result.json').get('completed') is not True:
        raise ValueError('Technical reinspection requires a completed worker output')
    return dict(available=True, previous_attempt=grant['source'], source_attempt=grant['source'],
        operation='reinspect', action='reinspect_stage', stage=stage, geometry_changed=False,
        automatic_acceptance=False, reason='Operator verified an inspector-only code repair. Reinspect retained '
        'completed output once, without generation or geometry changes; agent visual review is still required.')


def technical_trial_ids(state, role):
    if role != 'trellis':
        return []
    grant = technical_retry(state, 'solid', 'novel')
    if not grant:
        return []
    source = state.latest('solid')
    result = []
    for identity in source.get('reused_diagnostics', []):
        expected = grant['evidence'].get(identity)
        record = next((row for row in state.data['diagnostics'] if row['id'] == identity), None)
        if (not expected or expected['kind'] != 'diagnostic' or not record
                or record.get('owner') != role or record.get('B_available')
                or record.get('status') != 'completed' or record.get('result_hash') != expected['hash']
                or record.get('artifact_files') != expected['files']):
            raise ValueError('Technical retry diagnostic identity changed')
        if any(source['files'].get('trials/' + identity + '/' + name) != checksum
                for name, checksum in expected['files'].items() if name == 'program.py' or name.startswith('work/')):
            raise ValueError('Technical retry diagnostic was not the failed execution input')
        result.append(identity)
    return result


def technical_trial_sources(backend, role, stage, operation, code, parameters, identities):
    eligible = technical_trial_ids(backend.state, role)
    if not set(identities or []).intersection(eligible):
        return None
    original = backend.state.latest('solid')['solid_preparation_proposal']
    if (stage != 'solid' or operation != 'novel' or original.get('repair_source')
            or (parameters or {}).get('solid_source', 'cleanup') != 'cleanup'
            or object_hash(code) != technical_code_hash(backend.state, technical_retry(backend.state, stage, operation))
            or set(identities) != set(eligible) or len(identities) != len(eligible)):
        raise ValueError('Historical trials are only reusable by the exact authorized source-based technical retry')
    for side, hashes in backend.services.base.read(backend.run / 'inputs.json').items():
        backend.services.base.verify(backend.run / ('input_' + side), hashes)
    sources = []
    for identity in identities:
        record, directory, hashes = backend.diagnostic_trial(role, identity, require_current=False)
        expected = backend.state.data['workflow'][POLICY]['technical_retry']['evidence'][identity]
        if hashes != expected['files']:
            raise ValueError('Technical retry diagnostic artifact set changed')
        sources.append((identity, directory, hashes))
    return sources


def dispatch_signature(state, role, action, arguments, signature):
    if action not in ('execute_stage', 'execute_known', 'reinspect_stage') or not enabled(state):
        return signature
    stage = arguments.get('stage')
    operation = 'reinspect' if action == 'reinspect_stage' else arguments.get('operation', 'default')
    technical = technical_retry(state, stage, operation)
    replacement = grant(state, role, stage)
    if technical or replacement:
        return object_hash([signature, binding(), technical,
            replacement['binding'] if replacement else None])
    return signature


def reject_loop(state, role, action, before, result):
    if not enabled(state) or result.get('status') != 'rejected_by_controller':
        return None
    if result.get('error_type') not in ('ValueError', 'TypeError', 'KeyError', 'AttributeError'):
        return None
    if any(row.get('status') in ('running', 'reserved') for row in state.data.get('attempts', [])):
        return None
    key = object_hash([role, action, before, result.get('error_type'), result.get('reason')])
    failures = state.data.setdefault('workflow', {}).setdefault(POLICY, {}).setdefault('controller_rejections', {})
    failures[key] = failures.get(key, 0) + 1
    if failures[key] < 2:
        return None
    from .engineering import block
    return block(state, dict(category='worker_execution', error_type='ControllerContractStall',
        underlying_error_type=result['error_type'], reason=result.get('reason'), tool_executed=False,
        repeated_rejections=failures[key], geometry_verdict='not_established'),
        location=action, inputs=dict(scope=before, rejection=key))
