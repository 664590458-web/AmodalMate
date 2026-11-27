import math

from .storage import digest, object_hash
from .diagnostic_evidence import metric_findings


def measurements(state, attempt):
    from .candidate_review import MESH_FILES
    checksum = attempt.get('files', {}).get(MESH_FILES.get(attempt['stage'], ''))
    if not checksum:
        return []
    result = []
    for diagnostic in state.data.get('diagnostics', []):
        findings = diagnostic.get('findings') or {}
        if diagnostic.get('status') != 'completed' or diagnostic.get('result_hash') != object_hash(findings):
            continue
        files = diagnostic.get('artifact_files', {})
        root = state.directory / 'diagnostics' / diagnostic['id'] / 'sandbox'
        try:
            if not files or any(digest(root / name) != value for name, value in files.items()):
                continue
            findings = metric_findings(state, diagnostic)
        except (OSError, ValueError):
            continue
        for metric in findings.get('geometry_metrics', []):
            if metric.get('source_mesh_sha256') != checksum:
                continue
            if not all(type(metric.get(key)) in (int, float) and math.isfinite(metric[key]) for key in ('error', 'reference_length')):
                continue
            if metric['error'] < 0 or metric['reference_length'] <= 0:
                continue
            result.append(dict(metric, diagnostic=diagnostic['id'],
                reference_mesh_sha256=metric.get('reference_mesh_sha256', findings.get('reference_mesh_sha256')),
                program_sha256=files.get('program.py'), protocol=metric.get('measurement_protocol', findings.get('measurement_protocol')),
                protection=metric.get('protection_metrics', findings.get('protection_metrics'))))
    return result


def compare(before, after):
    keys = ('kind', 'units', 'reference_mesh_sha256', 'reference_length', 'program_sha256', 'protocol')
    comparable = all(before.get(key) == after.get(key) for key in keys)
    comparable = bool(comparable and before.get('reference_mesh_sha256') and before.get('program_sha256')
        and before.get('protocol') and before.get('protection') and after.get('protection'))
    if not comparable:
        return dict(improved=False, comparable=False, needs_same_protocol_remeasurement=True)
    protection = before['protection']
    current = after['protection']
    if (not isinstance(protection, dict) or not isinstance(current, dict)
            or set(protection) != set(current) or any(type(value) not in (int, float) or not math.isfinite(value)
            for value in [*protection.values(), *current.values()])):
        return dict(improved=False, comparable=False, needs_same_protocol_remeasurement=True)
    preserved = all(current[key] <= value + 1e-12 for key, value in protection.items())
    from .candidate_review import KINDS
    tolerance = KINDS.get(after['kind'])
    old_error, new_error = before['error'] / before['reference_length'], after['error'] / after['reference_length']
    passed = tolerance is not None and new_error <= tolerance + 1e-12
    improved = preserved and (old_error > 0 and new_error <= 0.95 * old_error or passed and old_error > tolerance)
    return dict(improved=bool(improved), comparable=True, protection_preserved=preserved,
        before=old_error, after=new_error, metric_passed=passed, geometry_accepted=False)


def evaluate(state, attempt, issue):
    previous_ids = {row['attempt'] for row in issue.get('local_reviews', [])}
    previous = [row for row in state.data['attempts'] if row['id'] in previous_ids and row['stage'] == attempt['stage']
        and row['id'] != attempt['id'] and row.get('started_at', 0) <= attempt.get('started_at', 0)]
    if not previous:
        return dict(improved=False, comparisons=[], reason='No comparable prior repair')
    pairs = []
    for current in measurements(state, attempt):
        for prior in measurements(state, previous[-1]):
            if current.get('kind') == prior.get('kind') and current.get('defect_id') == prior.get('defect_id'):
                pairs.append(dict(compare(prior, current), previous_diagnostic=prior['diagnostic'],
                    current_diagnostic=current['diagnostic'], kind=current['kind']))
    regression = any(row.get('comparable') and (not row.get('protection_preserved')
        or row.get('after', 0) > row.get('before', 0) + 1e-12) for row in pairs)
    return dict(improved=not regression and any(row['improved'] for row in pairs), comparisons=pairs,
        geometry_accepted=False)


def reconcile(state):
    from .recovery import active_issue
    issue = active_issue(state)
    if not issue or not issue.get('local_reviews'):
        return
    review = issue['local_reviews'][-1]
    attempt = next(row for row in state.data['attempts'] if row['id'] == review['attempt'])
    result = evaluate(state, attempt, issue)
    if result['improved'] and not review['improved']:
        issue.setdefault('progress_corrections', []).append(dict(attempt=attempt['id'], prior=review.copy(),
            proof=result, historical_failure_preserved=True))
        review['improved'] = True
        issue['consecutive_no_improvement'] = 0
