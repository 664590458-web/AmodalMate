import copy
import errno
import time
from pathlib import Path

from common import HERE, digest, object_hash, read, save


POLICY = 'unattended_execution_v1'
FILES = ('unattended_policy_v1.py', 'unattended_execution_v1.py', 'unattended_controller_v1.py',
    'unattended_scheduler_v1.py', 'unattended_worker_v1.py', 'unattended_measurements_v1.py',
    'unattended_services_v1.py', 'unattended_preflight_v1.py', 'ops/unattended_v1.py')
DEFAULTS = dict(worker_seconds=900, inspection_seconds=600, diagnostic_seconds=360,
    generation_seconds=1800, worker_memory_gib=32, heartbeat_seconds=10,
    request_resumes=1, cooldown_seconds=30, launch_retries=1,
    case_exit_grace_seconds=60, minimum_free_disk_gib=100, service_wait_seconds=600)
INSTRUCTIONS = '''Unattended execution, still the same four-role v1. Infrastructure/program failures are not
geometric verdicts. Read execution_classification and the actual stderr before changing geometry. A timeout or
memory limit calls for a bounded/local/chunked computation or supported repair, not a lower quality threshold.
Existing receipts, diagnostic windows and exact-input caches still apply; never repeat a diagnosis without
a specific unanswered question. Choose a materially different supported action if the current route is exhausted.
No extra approval round. MM's original visible_geometry_v1 and body review remain mandatory, as do TRELLIS/MM
consistency, current A/B interface checks, independent assembly inspection and global final review.
For authored assembly acceptance, /input/v1_measurements.py is a read-only generic numeric library. Load it with
sys.path.insert(0, '/input'); from v1_measurements import vector_angle_degrees, plane_separation, paired_distances.
These functions only measure; they do not choose interfaces, pair holes, set tolerances, or return acceptance.
Use current face support and current evidence to define the relations. No GT or historical case access is added.'''


def settings(values=None):
    result = dict(DEFAULTS)
    if values:
        if not isinstance(values, dict) or set(values) - set(result):
            raise ValueError('Unknown unattended execution setting')
        result.update(values)
    for name, value in result.items():
        minimum = 0 if name in ('request_resumes', 'launch_retries') else 1
        if type(value) is not int or value < minimum:
            raise ValueError('Invalid unattended execution setting: ' + name)
    if result['request_resumes'] > 2 or result['launch_retries'] > 2:
        raise ValueError('Recovery is bounded; at most two additional recovery windows')
    return result


def binding(values=None):
    return dict(version=POLICY, workflow_version='v1', settings=settings(values),
        sources={name: digest(HERE / name) for name in FILES},
        instructions_sha256=object_hash(INSTRUCTIONS), automatic_acceptance=False,
        geometry_thresholds_changed=False, generation_allowance_added=False)


def verify_binding(directory):
    spec = read(Path(directory) / 'spec.json')
    record = spec.get(POLICY)
    if not isinstance(record, dict) or record != binding(record.get('settings')):
        raise ValueError('Unattended entry requires its frozen new-run binding; no legacy upgrade')
    return record


def initialize(initializer, *args, unattended_settings=None, **kwargs):
    from workflow_resilience_v1 import initialize_review
    directory = Path(initialize_review(initializer, *args, **kwargs))
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('attempts') or state.get('transactions') or POLICY in spec:
        raise ValueError('Unattended initialization is for fresh runs only')
    spec[POLICY] = binding(unattended_settings)
    spec['verified_provider_route_v1'] = True
    state['spec_hash'] = object_hash(spec)
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory


def classify(error=None, state=None, ledger=None):
    from reliable_transport_v1 import RETRY_STATUSES

    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return dict(category='shared_storage', scope='batch', retryable=False, geometry_verdict='not_established')
    status = (state or {}).get('status', '')
    outcome = (state or {}).get('workflow', {}).get('bounded_recovery_v1', {}).get('outcome', {})
    if outcome.get('terminal'):
        return dict(category='unresolved_geometry', scope='case', retryable=False,
            geometry_verdict='not_established', final_case_failure=True, recovery_outcome=outcome)
    if ledger and status not in ('cancelled_by_user', 'paused_resource_budget', 'paused_no_progress', 'paused_needs_evidence', 'complete'):
        if ledger.get('http_status') in (401, 403):
            return dict(category='shared_authentication', scope='batch', retryable=False, geometry_verdict='not_established')
        if ledger.get('tool_executed') is False and ledger.get('error_category') == 'transient_request_or_truncated_stream':
            return dict(category='transient_request', scope='case', retryable=True, geometry_verdict='not_established')
        trace = ledger.get('stream_observation') or {}
        if (status in ('', 'active', 'paused_external_service') and ledger.get('status') == 'failed'
                and ledger.get('tool_executed') is False and ledger.get('http_status') in RETRY_STATUSES
                and ledger.get('error_category') == 'nonretryable_request_failure'
                and not any(trace.get(key) for key in ('terminal', 'completed', 'invalid'))):
            return dict(category='transient_request', scope='case', retryable=True, geometry_verdict='not_established')
    category = {'paused_technical_recovery': 'technical_recovery_unresolved',
        'cancelled_by_user': 'user_cancelled', 'paused_resource_budget': 'run_budget',
        'paused_no_progress': 'no_progress', 'paused_needs_evidence': 'unresolved_geometry',
        'paused_uncertain_execution': 'uncertain_execution', 'complete': 'complete'}.get(status)
    if category is None:
        category = 'program_error' if isinstance(error, (SyntaxError, NameError, TypeError)) else 'execution_error'
    return dict(category=category, scope='case', retryable=False,
        geometry_verdict='accepted' if status == 'complete' else 'not_established')


def event(directory, kind, **fields):
    path = Path(directory) / 'unattended/events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with path.open('a') as stream:
        stream.write(json.dumps(dict(at=time.time(), event=kind, **fields), ensure_ascii=False, allow_nan=False) + '\n')


def latest_request(directory, state):
    transactions = state.get('transactions', [])
    if not transactions:
        return None
    path = Path(directory) / 'agents' / transactions[-1]['role'] / 'api_ledger.json'
    rows = read(path) if path.exists() else []
    return rows[-1] if rows else None


def remaining_seconds(directory, now=None):
    spec, state = (read(Path(directory) / name) for name in ('spec.json', 'state.json'))
    transactions = state.get('transactions', [])
    elapsed = 0 if not transactions else (time.time() if now is None else now) - transactions[0]['started_at']
    return max(0., spec['resource_limits']['elapsed_seconds'] - max(0., elapsed))


def compact_arguments(arguments):
    result = copy.deepcopy(arguments)
    if 'code' in result:
        result['code_sha256'] = object_hash(result.pop('code'))
    return result
