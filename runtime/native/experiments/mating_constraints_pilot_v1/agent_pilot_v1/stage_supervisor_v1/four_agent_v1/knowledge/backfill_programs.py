from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import digest, object_hash, read, save


def main():
    from knowledge.store import available
    if available(ROOT / 'memory'):
        raise ValueError('Legacy backfill is disabled after structured migration; archived programs and originals must remain unchanged')
    updates = []
    for record_path in (ROOT / 'memory').glob('*/learned/*/record.json'):
        entry = read(record_path)
        evidence = entry.get('evidence', {})
        if not evidence.get('run') or not evidence.get('attempt'):
            continue
        run = Path(evidence['run']).resolve()
        if not run.is_relative_to(ROOT / 'runs'):
            continue
        attempt = evidence['attempt']
        program = run / 'attempts' / attempt / 'sandbox/program.py'
        if not program.is_file():
            updates.append(dict(id=entry['id'], status='program_not_found'))
            continue
        code = program.read_text()
        if object_hash(code) != evidence.get('code_sha256'):
            updates.append(dict(id=entry['id'], status='recorded_code_hash_mismatch_not_copied'))
            continue
        destination = record_path.parent / 'program.py'
        destination.write_text(code)
        state = read(run / 'state.json')
        source_attempt = next(row for row in state['attempts'] if row['id'] == attempt)
        plan = source_attempt.get('plan') or {}
        entry.update(code_path=str(destination), code_sha256=digest(destination),
            procedure=[plan.get(key, '') for key in ('cause', 'change', 'expected_check')],
            method_version=entry.get('method_version', object_hash([entry['id'], evidence])),
            failure_records=[evidence] if evidence.get('hard_pass') is False else entry.get('failure_records', []),
            backfill=dict(source=str(program), source_sha256=digest(program), validation_level_unchanged=True))
        save(record_path, entry)
        updates.append(dict(id=entry['id'], status='code_and_plan_preserved', owner=entry['owner'], maturity=entry['maturity']))
    save(ROOT / 'reports/experience_backfill.json', dict(updates=updates, original_run_files_modified=False))


if __name__ == '__main__':
    main()
