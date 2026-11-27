import copy
import json
from pathlib import Path
import time

from common import digest, object_hash, read, verify
from key_delivery_v1 import Controller as DeliveryController
from authored_acceptance_v1 import REPORT, validate_current
import authored_acceptance_contract_v1 as contract
import collaboration


INSTRUCTIONS = '''Authorized deferred-validation reconciliation for this existing v1 run, not new geometry:
The prior repair review correctly left future assembly checks unknown. Accepted assembly now exists, but old version eligibility still uses the earlier unknown checks. Do not claim this bookkeeping issue requires regenerating or refitting geometry. Global can use its existing consult_role to ask assembly to reconcile ONLY the displayed deferred checks against the actual accepted assembly, authored measurements, images and declared limitations. Assembly may attach deferred_validation to its existing return_advice, with {token,checks:{each exact displayed unknown validation string:"pass"},evidence_ids:[repair_id,assembly_id],method_id,report_sha256,covered_requirements:[all displayed requirement ids],reason}. Submit this ONLY if the evidence actually resolves every displayed check; otherwise explain unresolved issues in ordinary return_advice without this field. Do not upgrade unsupported strength, motion, hidden-GT restoration or unrelated geometric claims.
This supplements review metadata only: prior repair assessment and version remain in history, a new comparison version is derived using the ORIGINAL eligibility function, and artifact hashes do not change. No numeric failure, changed input, failed repair check, stale registration or unaccepted assembly can be overridden. It is not an approval or new experiment. Global must then make its normal approve_handoff decision with current acceptance_review and version_choice. All original quantitative checks, qualitative structure review, role restrictions and retention remain in force. The newer acceptance-reuse optimization is NOT being installed into this frozen run.'''


def current_evidence(state):
    assembly, repair = state.latest('assembly'), state.latest('repair')
    pending = state.data.get('pending') or {}
    if (not assembly or not repair or assembly['status'] != 'accepted' or repair['status'] != 'accepted'
            or assembly['receipt']['hard_pass'] is not True or repair['receipt']['hard_pass'] is not True
            or pending.get('kind') != 'handoff' or pending.get('stage') != 'assembly'
            or pending.get('attempt') != assembly['id']):
        raise ValueError('Deferred resolution requires accepted repair and assembly awaiting original global handoff')
    version = next((row for row in state.data['versions'] if row['id'] == assembly.get('version_id')), None)
    if (not version or version['basis'] != collaboration.basis(state)
            or version['repair_attempt'] != repair['id'] or version['repair_hash'] != repair['artifact_hash']
            or version['assembly_attempt'] != assembly['id'] or version['assembly_hash'] != assembly['artifact_hash']):
        raise ValueError('Current version and repair/assembly artifacts must remain compatible')
    if assembly.get('dependencies', {}).get('repair') != repair['id']:
        raise ValueError('Assembly is not bound to the current accepted repair')
    verify(contract.root_for(state, repair), repair['files'])
    record, definition, report = validate_current(state, assembly)
    assessment = repair.get('repair_assessment', {})
    checks = assessment.get('checks', {})
    if assessment.get('preservation') != 'preserved' or not checks or any(value not in ('pass', 'unknown') for value in checks.values()):
        raise ValueError('Failed, missing or degraded repair assessments cannot be resolved by this path')
    if version['comparison']['structure'] != 'preserved' or version['comparison']['fit'] == 'worse':
        raise ValueError('Current assembly comparison does not support reconciliation')
    evidence = dict(repair_id=repair['id'], assembly_id=assembly['id'], version_id=version['id'],
        repair_hash=repair['artifact_hash'], assembly_hash=assembly['artifact_hash'],
        assessment_hash=object_hash(assessment), unknown_checks=[key for key, value in checks.items() if value == 'unknown'],
        method_id=record['id'], report_sha256=digest(contract.root_for(state, assembly) / REPORT),
        covered_requirements=[row['id'] for row in definition['requirements']], basis=version['basis'])
    evidence['token'] = object_hash(evidence)
    return evidence


def resolve(state, payload):
    consultation = state.data.get('consultation') or {}
    if state.data['status'] != 'active' or state.role() != 'assembly' or consultation.get('role') != 'assembly':
        raise PermissionError('Only the consulted assembly owner may supplement its deferred validation')
    collaboration.exact(payload, 'token checks evidence_ids method_id report_sha256 covered_requirements reason', 'deferred_validation')
    evidence = current_evidence(state)
    if not evidence['unknown_checks'] or payload['token'] != evidence['token']:
        raise ValueError('Current unresolved deferred-validation token required')
    if (not isinstance(payload['checks'], dict) or set(payload['checks']) != set(evidence['unknown_checks'])
            or any(value != 'pass' for value in payload['checks'].values())):
        raise ValueError('Resolve only every displayed unknown check; existing pass/fail checks cannot be rewritten')
    if (payload['evidence_ids'] != [evidence['repair_id'], evidence['assembly_id']]
            or payload['method_id'] != evidence['method_id'] or payload['report_sha256'] != evidence['report_sha256']
            or sorted(payload['covered_requirements']) != sorted(evidence['covered_requirements'])):
        raise ValueError('Supplement must cite the actual current repair, assembly and complete acceptance evidence')
    collaboration.text(payload['reason'], 'deferred validation reason')
    repair, assembly = state.latest('repair'), state.latest('assembly')
    before = copy.deepcopy(repair['repair_assessment'])
    proposal = {key: copy.deepcopy(before[key]) for key in ('plan_id', 'checks', 'preservation', 'reason')}
    proposal['checks'].update(payload['checks'])
    proposal['reason'] = payload['reason']
    updated = collaboration.repair_review(state, repair, proposal)
    version = next(row for row in state.data['versions'] if row['id'] == evidence['version_id'])
    comparison = {key: copy.deepcopy(version['comparison'][key]) for key in
        ('baseline_version', 'structure', 'fit', 'recommendation', 'reason', 'evidence_ids')}
    snapshot = copy.deepcopy(state.data)
    try:
        repair['repair_assessment'] = updated
        comparison = collaboration.comparison(state, assembly, comparison)
        replacement = collaboration.record_version(state, assembly, comparison)
        if not replacement['eligible']:
            raise ValueError('Original eligibility checks still reject this version')
        resolution = dict(id='deferred_%03d' % len(state.data.get('deferred_validations', [])),
            role='assembly', submitted=copy.deepcopy(payload), evidence=evidence,
            before=before, after=copy.deepcopy(updated), prior_version=evidence['version_id'],
            replacement_version=replacement['id'], at=time.time(), geometry_modified=False,
            new_geometric_evidence=False, global_approval_required=True)
        repair.setdefault('repair_assessment_updates', []).append(resolution)
        state.data.setdefault('deferred_validations', []).append(resolution)
        state.commit()
    except Exception:
        state.data = snapshot
        raise
    return dict(status='deferred_validation_resolved', version_id=replacement['id'],
        eligible=replacement['eligible'], global_approval_required=True, new_geometric_evidence=False)


class Controller(DeliveryController):
    def __init__(self, directory):
        overlay = Path(directory).parent.parent / 'reports' / Path(directory).name / 'deferred_recovery_v1/overlay.json'
        authorization = read(overlay)
        if authorization.get('run') != str(Path(directory).resolve()) or not authorization.get('user_authorization'):
            raise ValueError('Explicit run-local recovery authorization required')
        for filename, checksum in authorization['overlay_sources'].items():
            if digest(filename) != checksum:
                raise ValueError('Recovery overlay changed: ' + filename)
        if digest(Path(directory) / 'spec.json') != authorization['spec_sha256']:
            raise ValueError('Frozen run spec changed')
        if digest(Path(directory) / 'release.json') != authorization['release_sha256']:
            raise ValueError('Frozen run release changed')
        super().__init__(directory)

    def snapshot(self, role):
        messages = copy.deepcopy(super().snapshot(role))
        if role not in ('global', 'assembly'):
            return messages
        messages[0]['content'] += '\n' + INSTRUCTIONS
        try:
            evidence = current_evidence(self.state)
        except ValueError as error:
            evidence = dict(available=False, reason=str(error))
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(
            dict(deferred_validation_recovery=evidence), ensure_ascii=False)))
        return messages

    def execute(self, role, action, args):
        if 'deferred_validation' not in args:
            return super().execute(role, action, args)
        if role != 'assembly' or action != 'return_advice':
            raise PermissionError('Deferred validation only accompanies assembly return_advice')
        if set(args) - {'advice', 'evidence_ids', 'deferred_validation'} or not isinstance(args.get('advice'), str):
            raise ValueError('Use ordinary advice/evidence_ids plus deferred_validation')
        resolution = resolve(self.state, args['deferred_validation'])
        forwarded = {key: value for key, value in args.items() if key != 'deferred_validation'}
        forwarded['advice'] += '\nDeferred validation reconciled into ' + resolution['version_id'] + '; global approval is still required.'
        result = super().execute(role, action, forwarded)
        return dict(result, deferred_validation=resolution)
