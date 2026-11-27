import json

from common import STAGES, verify
import task_card


def current_ids(state):
    result = {row['id'] for row in state.data['diagnostics']
        if row['status'] == 'completed' and row['scope'] == state.scope()}
    candidate = state.latest('candidates')
    if candidate and candidate['status'] == 'accepted':
        result.add(candidate['id'])
    result.update(row['preflight_id'] for row in task_card.region_failures(state))
    return result


def failure_problem(state, row):
    if row.get('stage') not in ('repair', 'assembly') or row.get('status') != 'rejected':
        return 'not_reviewed_failed_repair_or_assembly'
    if not row.get('receipt') or not row.get('artifact_hash') or not row.get('review'):
        return 'missing_inspected_failure'
    for stage in STAGES[:STAGES.index('repair')]:
        if row.get('dependencies', {}).get(stage) != state.data['current'].get(stage):
            return 'stale_baseline_or_candidates'
    return None


def context(state):
    return dict(current_evidence_ids=sorted(current_ids(state)),
        available_failure_refs=[dict(id=row['id'], artifact_hash=row['artifact_hash'],
            reason=row['review'].get('reason', '')[:1200])
            for row in state.data['attempts'] if failure_problem(state, row) is None][-5:],
        contract='evidence_ids: current completed diagnostics/accepted candidates/preflight. '
            'failure_refs: optional [{id,artifact_hash,reason}] for inspected rejected repair/assembly in THIS run '
            'with the same upstream dependencies. Failure refs explain changed strategy; never prove geometry or authorize edits.')


def _fail(rejected, valid):
    raise ValueError(json.dumps(dict(code='REGION_EVIDENCE_BINDING', rejected=rejected[:8],
        current_evidence_ids=sorted(valid)[:12],
        next_action='Correct the specified reference fields; obtain fresh diagnosis for stale scope. '
            'Put an inspected same-baseline failed attempt in failure_refs, never evidence_ids. '
            'Keep current geometry evidence and submit for global review.'), ensure_ascii=False))


def validate(proposal, state, backend, allowed):
    valid = set(allowed) & current_ids(state)
    rows = {row['id']: row for row in state.data['diagnostics'] + state.data['attempts']}
    rejected = []
    cited = proposal.get('evidence_ids')
    if not isinstance(cited, list) or not cited or len(cited) > 32 or any(not isinstance(item, str) for item in cited):
        _fail([dict(field='evidence_ids', reason='nonempty_current_reference_list_required')], valid)
    for identity in cited:
        if identity in valid:
            continue
        row = rows.get(identity)
        if row is None:
            reason = 'unknown_id'
        elif row.get('stage') in ('repair', 'assembly'):
            reason = 'wrong_reference_type_use_failure_refs'
        elif row.get('status') != 'completed':
            reason = 'not_completed_current_diagnostic'
        else:
            reason = 'stale_scope'
        rejected.append(dict(field='evidence_ids', id=identity, reason=reason))
    refs = proposal.get('failure_refs', [])
    if not isinstance(refs, list) or len(refs) > 5:
        _fail([dict(field='failure_refs', reason='at_most_five_typed_refs')], valid)
    seen = set()
    for reference in refs:
        if not isinstance(reference, dict) or set(reference) != {'id', 'artifact_hash', 'reason'}:
            rejected.append(dict(field='failure_refs', reason='expected_id_artifact_hash_reason'))
            continue
        identity = reference['id']
        if not isinstance(identity, str) or not isinstance(reference['reason'], str) or not 12 <= len(reference['reason']) <= 1200:
            rejected.append(dict(field='failure_refs', reason='invalid_id_or_missing_counterexample_explanation'))
            continue
        row = rows.get(identity)
        problem = 'unknown_id' if row is None else failure_problem(state, row)
        if identity in seen:
            problem = 'duplicate_reference'
        seen.add(identity)
        if problem is None and reference['artifact_hash'] != row['artifact_hash']:
            problem = 'stale_artifact_hash'
        if problem is None:
            try:
                if not row.get('files'):
                    raise ValueError('missing artifact manifest')
                verify(backend.root(row), row['files'])
            except (ValueError, OSError) as error:
                problem = 'failure_artifact_unavailable_or_changed: ' + str(error)[:160]
        if problem:
            rejected.append(dict(field='failure_refs', id=identity, reason=problem))
    if rejected:
        _fail(rejected, valid)
    return proposal
