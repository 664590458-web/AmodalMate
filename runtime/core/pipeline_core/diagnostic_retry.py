from pathlib import Path

from .storage import digest


KEY = 'unstarted_diagnostic_retry_authorizations_v1'


def binding():
    folder = Path(__file__).parent
    return {name: digest(folder / name) for name in ('diagnostic_retry.py', 'transactions.py', 'worker_jobs.py')}


def consume(state, prior):
    if prior is None or prior.get('action') != 'diagnose':
        return False
    result = prior.get('result', {})
    if result.get('category') != 'controller_infrastructure' or result.get('status') != 'execution_failed':
        return False
    grants = state.data.get(KEY, [])
    grant = next((row for row in grants if row.get('transaction') == prior['id'] and row.get('status') == 'available'), None)
    if grant is None:
        return False
    expected = dict(run=str(state.directory.resolve()), spec_hash=state.data['spec_hash'],
        scope=state.scope(), signature=prior.get('signature'), implementation=binding())
    if any(grant.get(key) != value for key, value in expected.items()):
        raise ValueError('Unstarted diagnostic retry authorization is stale')
    diagnostic = next((row for row in state.data.get('diagnostics', []) if row['id'] == grant['diagnostic']), None)
    if (not diagnostic or diagnostic.get('status') != 'failed'
            or diagnostic.get('failed_transaction') != prior['id']
            or diagnostic.get('execution_classification', {}).get('worker_started') is not False):
        raise ValueError('Diagnostic retry requires reconciled pre-dispatch failure evidence')
    directory = state.directory / 'diagnostics' / diagnostic['id']
    if any((directory / name).exists() for name in ('diagnostic_job.json', 'diagnostic.log', 'sandbox')):
        raise ValueError('Possibly executed diagnostic cannot use a pre-dispatch retry')
    grant.update(status='consumed', consumed_by=state.data['transactions'][-1]['id'])
    state.commit()
    return True
