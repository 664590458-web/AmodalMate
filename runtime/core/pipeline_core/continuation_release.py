import copy
from pathlib import Path
from types import SimpleNamespace
import time

from .binding import BINDING, PROTECTED, release_record
from .boundary import UNFINISHED, protected_hashes
from .continuation import KEY, POLICY, candidate_identity
from .processes import same_process
from .storage import digest, lock, object_hash, read, save, verify_files, restore_bytes


AUTHORIZED = ('review_17986_20261103_v1', 'review_05698_20261103_v1', 'review_07669_20261103_v1')


def idle(directory, state):
    if any(row.get('status') in UNFINISHED for key in ('transactions', 'attempts', 'diagnostics')
            for row in state.get(key, [])):
        raise ValueError('Uncommitted execution cannot be migrated')
    for path in (directory / 'unattended/workers').glob('*.json'):
        if same_process(read(path).get('process')):
            raise ValueError('A bound worker is still alive')
    if state.get('status') in ('complete', 'cancelled_by_user', 'paused_by_user'):
        raise PermissionError('Never reopen completed, cancelled or manually paused cases')


def resumed_state(directory, before, spec, *, revision=False):
    after = copy.deepcopy(before)
    workflow = after.setdefault('workflow', {})
    bounded = workflow.setdefault('bounded_recovery_v1', {})
    prior = dict(status=before['status'], stop_reason=before.get('stop_reason'),
        pending=copy.deepcopy(before.get('pending')), outcome=copy.deepcopy(bounded.get('outcome')),
        state_sha256=object_hash(before), authorization='Explicit user plan: 17986 → 05698 → 07669',
        at=time.time(), usage_reset=False, upstream_reopened=False)
    workflow.setdefault('operator_resumptions', []).append(prior)
    bounded.pop('outcome', None)
    workflow.pop('defer_after_commit', None)
    workflow.pop('queued_strategy', None)
    after.update(spec_hash=object_hash(spec), status='active', consultation=None,
        stop_reason=None, directive='User-authorized assembly continuation. Preserve all accepted upstream. '
        'Select a supported hypothesis without proving uniqueness; geometry evidence may use bounded read-only diagnosis. '
        'Use validated execution checkpoints for technical failures; final acceptance remains mandatory.')
    stage = 'solid' if directory.name == AUTHORIZED[1] else 'candidates' if directory.name == AUTHORIZED[0] else 'assembly'
    owner = 'trellis' if stage == 'solid' else 'assembly'
    after['pending'] = dict(kind='escalation', from_stage=stage, source_role=owner,
        reason='Explicit user-authorized continuation on retained current artifacts', local_repair_status='uncertain')
    if revision:
        after['pending'] = copy.deepcopy(before.get('pending'))
        after['consultation'] = copy.deepcopy(before.get('consultation'))
        after['directive'] = ('Controller repair at a committed checkpoint. Continue the existing authorized branch; '
            'retain completed diagnostic receipts and read-only computation counts. Do not replay successful tools. '
            'Inspect the recorded findings rather than repeating the last diagnostic. ' + (before.get('directive') or ''))
    after['events'].append(dict(kind='operator_resume', authorization=prior, stage=stage))
    ledger = workflow.setdefault(KEY, dict(trials=[], diagnosis_groups=[]))
    for attempt in after['attempts']:
        if attempt['stage'] != 'assembly':
            continue
        current = dict(after['current'], **attempt.get('dependencies', {}))
        view = SimpleNamespace(spec=spec, data=dict(after, current=current))
        view.latest = lambda stage, current=current: next((row for row in after['attempts'] if row['id'] == current.get(stage)), None)
        try:
            identity = candidate_identity(view)
        except (ValueError, KeyError):
            identity = object_hash(dict(historical_candidate=attempt.get('dependencies', {}).get('candidates'),
                source=attempt.get('dependencies', {}).get('solid')))
        record = next((row for row in ledger['trials'] if row['identity'] == identity), None)
        if record is None:
            record = dict(identity=identity, issue=bounded.get('active_issue'), attempts=[],
                candidate_attempt=attempt.get('dependencies', {}).get('candidates'), historical=True)
            ledger['trials'].append(record)
        if attempt['id'] not in record['attempts']:
            record['attempts'].append(attempt['id'])
    if directory.name == AUTHORIZED[1] and not revision:
        issue = next((row for row in bounded.get('issues', []) if row['id'] == bounded.get('active_issue')), None)
        latest = next(row for row in after['attempts'] if row['id'] == after['current']['solid'])
        if issue:
            refs = latest.get('plan', {}).get('evidence_ids', [])
            prior_diagnostics = [identity for identity in refs if identity.startswith('diagnostic_')]
            last = max(prior_diagnostics, default='')
            issue['repair_evidence'] = [row['id'] for row in after.get('diagnostics', []) if row['id'] <= last]
            ledger['historical_progress_note'] = dict(before_percent=8.87, after_percent=3.12,
                final_limit_percent=3.0, accepted=False, comparability='requires_same_program_remeasurement',
                previous_failures_preserved=True)
    return after


def reconcile(directory, journal_path):
    directory = Path(directory)
    journal = read(journal_path)
    verify_files(journal['protected'])
    for name, change in journal['changes'].items():
        path = directory / name
        actual = read(path) if path.exists() else None
        if actual not in (change['before'], change['after']):
            raise ValueError('Migration refuses to overwrite new activity: ' + name)
    for name, change in journal['changes'].items():
        save(directory / name, change['after'])
    journal.update(status='committed', at=time.time(), usage_reset=False)
    save(journal_path, journal)
    return journal


def migrate(directory, source_root, release_root, expected):
    directory, source_root, release_root = map(lambda value: Path(value).resolve(), (directory, source_root, release_root))
    if directory.name not in AUTHORIZED or directory.parent != source_root / 'runs':
        raise PermissionError('This one-time authorization covers exactly three named existing runs')
    journal_path = directory / 'core_runtime/assembly_continuation_migration.json'
    with lock(directory / 'runner.lock'), lock(directory / 'core_runtime/publication.lock'):
        if journal_path.exists() and read(journal_path).get('status') == 'committed':
            bound = read(directory / BINDING)
            if bound['release_root'] != str(release_root):
                current = read(directory / 'state.json')
                if current.get('status') not in ('paused_technical_recovery', 'paused_workflow_infrastructure'):
                    raise PermissionError('A started runtime can change only after a committed technical pause')
                journal_path = directory / 'core_runtime' / ('continuation_revision_' + release_root.name + '.json')
        if journal_path.exists():
            prior = read(journal_path)
            if prior.get('status') in ('withdrawn_before_execution', 'withdrawing'):
                raise PermissionError('Withdrawn operator authorization must not be automatically reactivated')
            if prior.get('status') == 'committed':
                if read(directory / BINDING)['release_root'] != str(release_root):
                    raise ValueError('Existing migration belongs to another release')
                return prior
            return reconcile(directory, journal_path)
        before = read(directory / 'state.json')
        idle(directory, before)
        verify_files(expected)
        manifest = release_record(release_root)
        verify_files(manifest['baseline_sources'])
        old_spec = read(directory / 'spec.json')
        if KEY in old_spec and journal_path.name == 'assembly_continuation_migration.json':
            raise ValueError('Continuation already bound without this migration journal')
        spec = dict(old_spec, **{KEY: POLICY})
        after = resumed_state(directory, before, spec,
            revision=journal_path.name.startswith('continuation_revision_'))
        binding = dict(version='consolidated_runtime_binding_v1', source_root=str(source_root),
            release_root=str(release_root), release=release_root.name,
            manifest_sha256=digest(release_root / 'manifest.json'),
            legacy_files={name: digest(directory / name) for name in PROTECTED},
            created_at=time.time(), business_policy_changed=True, intentional_change=KEY, usage_reset=False)
        changes = {'spec.json': dict(before=old_spec, after=spec),
            'state.json': dict(before=before, after=after),
            BINDING: dict(before=read(directory / BINDING) if (directory / BINDING).exists() else None, after=binding)}
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=directory / 'core_runtime') as temporary:
            path = Path(temporary) / 'spec.json'
            save(path, spec)
            binding['legacy_files']['spec.json'] = digest(path)
        new_spec_hash = binding['legacy_files']['spec.json']
        for name in ('unattended/active_clock.json', 'unattended/decision.json'):
            path = directory / name
            if not path.exists():
                continue
            previous = read(path)
            updated = copy.deepcopy(previous)
            if name.endswith('active_clock.json'):
                if previous.get('active') is not None:
                    raise ValueError('An active or unreconciled clock cannot be rebound')
                if previous.get('binding', {}).get('spec_sha256') != digest(directory / 'spec.json'):
                    raise ValueError('Old active clock binding is stale')
                updated['binding']['spec_sha256'] = new_spec_hash
            else:
                if previous.get('phase') != 'committed' or previous.get('spec_sha256') != digest(directory / 'spec.json'):
                    raise ValueError('Only a committed current decision checkpoint may be rebound')
                updated['spec_sha256'] = new_spec_hash
            changes[name] = dict(before=previous, after=updated)
        for name, change in changes.items():
            path = directory / name
            if change['before'] is not None:
                change['before_text'] = path.read_text()
                change['before_sha256'] = digest(path)
        journal = dict(status='prepared', changes=changes, protected=protected_hashes(directory),
            old_terminal_preserved=True, authorization=list(AUTHORIZED), usage_reset=False)
        save(journal_path, journal)
        return reconcile(directory, journal_path)


def withdraw_before_execution(directory):
    directory = Path(directory)
    with lock(directory / 'runner.lock'), lock(directory / 'core_runtime/publication.lock'):
        paths = [directory / 'core_runtime/assembly_continuation_migration.json',
            *sorted((directory / 'core_runtime').glob('continuation_revision_*.json'))]
        records = [(path, read(path)) for path in paths if path.exists()]
        pending = [(path, record) for path, record in records if record.get('status') == 'withdrawing']
        binding = read(directory / BINDING) if (directory / BINDING).exists() else None
        matching = pending or [(path, record) for path, record in records if record.get('status') == 'committed'
            and record['changes'][BINDING]['after'] == binding]
        if len(matching) != 1:
            raise ValueError('No unique committed or withdrawing migration matches the current binding')
        journal_path, journal = matching[0]
        verify_files(journal['protected'])
        if journal['status'] not in ('committed', 'withdrawing'):
            raise ValueError('Only a committed migration or interrupted withdrawal can be withdrawn')
        for name, change in journal['changes'].items():
            path = directory / name
            actual = read(path) if path.exists() else None
            allowed = (change['before'], change['after']) if journal['status'] == 'withdrawing' else (change['after'],)
            if actual not in allowed:
                raise ValueError('New activity exists; never restore an old state over actual requests, cost or execution')
            if change['before'] is not None:
                import hashlib
                import json
                content = change['before_text'].encode()
                if json.loads(content) != change['before'] or hashlib.sha256(content).hexdigest() != change['before_sha256']:
                    raise ValueError('Saved rollback bytes differ from the reviewed old state')
        journal['status'] = 'withdrawing'
        save(journal_path, journal)
        for name, change in reversed(list(journal['changes'].items())):
            if change['before'] is None:
                (directory / name).unlink(missing_ok=True)
            else:
                content = change['before_text']
                restore_bytes(directory / name, content.encode(), change['before_sha256'])
        journal['status'] = 'withdrawn_before_execution'
        save(journal_path, journal)
        return journal
