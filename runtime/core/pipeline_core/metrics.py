from collections import Counter
from pathlib import Path
import statistics
import time

from .storage import digest, read, save
from .timing import account


def measure(root, name):
    run = root / 'runs' / name
    state, spec = read(run / 'state.json'), read(run / 'spec.json')
    transactions = state.get('transactions', [])
    actions = Counter(row.get('action', 'pending') for row in transactions)
    trellis = [row for row in transactions if row['role'] == 'trellis']
    rejected = [row for row in transactions if row.get('action') == 'malformed_decision'
        or row.get('result', {}).get('status') in ('rejected_by_controller', 'rejected_before_tool')]
    calls = [row for path in (run / 'agents').glob('*/api_ledger.json') for row in read(path)]
    reports = [dict(attempt=row['id'], stage=row['stage'], status=row['status'],
        level=row.get('geometry_review', {}).get('review_level'),
        final_pass=row.get('geometry_review', {}).get('geometry_final_pass'))
        for row in state.get('attempts', []) if row.get('geometry_review')]
    delivery = run / 'workflow/delivery.json'
    return dict(run_name=name, case_id=spec['case_id'], type=spec['attachment_type'], status=state['status'],
        stop_reason=state.get('stop_reason'), current=state['current'],
        review_enabled=spec.get('workflow_convergence_v1', {}).get('review_efficiency') == 'review_efficiency_v1',
        mixed_version=spec.get('workflow_convergence_v1', {}).get('review_efficiency') == 'review_efficiency_v1'
            and bool(transactions) and not any(row.get('kind') == 'explicit_current_review_experiment'
                for row in state.get('events', [])),
        timing=account(run), actions=dict(actions), trellis_decisions=len(trellis),
        review_decisions=actions['review_stage'], method_retrievals=actions['retrieve_methods'],
        method_reads=actions['read_method'], diagnostic_requests=actions['diagnose'],
        diagnostic_cache_hits=sum(bool(row.get('result', {}).get('cached'))
            for row in transactions if row.get('action') == 'diagnose'),
        field_rework=[dict(transaction=row['id'], action=row.get('action'), reason=row.get('result', {}).get('reason'))
            for row in rejected],
        request_statuses=dict(Counter(row['status'] for row in calls)),
        unknown_usage_requests=sum(row.get('usage') is None for row in calls),
        reported_tokens=sum((row.get('usage') or {}).get('total_tokens', 0) for row in calls),
        geometry_reviews=reports, independently_delivered=state['status'] == 'complete' and delivery.exists()
            and read(delivery).get('status') == 'complete',
        spec_sha256=digest(run / 'spec.json'))


def summarize(rows):
    completed = [row for row in rows if row['independently_delivered']]
    result = dict(total=len(rows), delivered=len(completed),
        states=dict(Counter(row['status'] for row in rows)),
        field_rework_all_cases=sum(len(row['field_rework']) for row in rows),
        requests_all_cases=sum(sum(row['request_statuses'].values()) for row in rows))
    result['completed_case_medians'] = {key: statistics.median(values) if values else None
        for key in ('active_seconds', 'api_seconds', 'compute_seconds', 'coordination_seconds')
        for values in [[row['timing'][key] for row in completed if row['timing'].get('available')]]}
    return result


def update_cohort(root, report, audit):
    baseline_path = audit / 'comparison_baseline_complete.json'
    if not baseline_path.exists():
        names = [row['run_name'] for row in read(report / 'campaign_status.json')['cases']]
        names.extend(row['run_name'] for row in read(root / 'batches/additional_ten_latest_20261102_v1/plan.json')['cases'])
        assert len(names) == len(set(names)) == 30
        baseline = [measure(root, name) for name in names]
        save(baseline_path, dict(at=time.time(), runs=baseline, summary=summarize(baseline),
            policy='Fixed historical cohort, including unresolved cases. Mixed-version cases are labelled, not pure controls.'))
        baseline_path.chmod(0o444)
    cases = read(audit / 'config.json')['cases']
    rows = [measure(root, row['run_name']) for row in cases if (root / 'runs' / row['run_name'] / 'state.json').exists()]
    save(audit / 'comparison.json', dict(at=time.time(), experimental_runs=rows, summary=summarize(rows),
        baseline=str(baseline_path), causal_improvement_established=False,
        quality_assessment='Independent final acceptance plus GT/assembly visuals and hole/structure evidence; not success status alone.',
        warning='Different source cases, source-only screening and supplier time confound comparisons. '
            'Completed-only medians are secondary; report failures and total requests as well. '
            'API time is request wall time, not provider compute time. No 30% reduction claimed.'))
    return rows


class SequenceMetrics:
    def __init__(self, root, report, cohorts, audit, batches):
        self.root = Path(root)
        self.report = Path(report)
        self.cohorts = tuple(map(Path, cohorts))
        self.audit = Path(audit)
        self.batches = tuple(map(Path, batches))

    def __call__(self):
        for cohort in self.cohorts:
            update_cohort(self.root, self.report, cohort)
        receipts = {}
        for batch in self.batches:
            for row in read(batch / 'queue.json')['cases']:
                state = read(self.root / 'runs' / row['run_name'] / 'state.json')
                if state.get('memory_start_snapshot'):
                    receipts[row['run_name']] = state['memory_start_snapshot']
        save(self.audit / 'first_launch_receipts.json', dict(at=time.time(), runs=receipts,
            snapshot_taken_at_first_actual_launch=True, no_mid_run_refresh=True))
