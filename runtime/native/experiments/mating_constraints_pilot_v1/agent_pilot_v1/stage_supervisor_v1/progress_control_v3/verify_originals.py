from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import AGENT, OLD, PILOT, ROOT, digest, read, save


def main():
    frozen = {}
    for case in ('case_034', 'case_077', 'case_085'):
        directory = OLD/'cases'/case
        frozen.update({str(directory/name): checksum for name, checksum in read(directory/'frozen_prediction.json')['files'].items()})
    for name in ('agent_release.json', 'generation_release.json', 'all_predictions_frozen.json'):
        frozen.update(read(OLD/name)['files'])
    adaptive = AGENT/'adaptive_repair_v1'
    for case in ('case_034', 'case_085'):
        record = read(adaptive/'cases'/case/'input_freeze.json')
        frozen.update(record['source_files'])
        frozen.update(record['files'])
    frozen.update(read(adaptive/'final_artifact_freeze.json')['files'])
    frozen.update(read(PILOT/'planar_001_dimensions_v1/protected_before.json'))
    for directory in (ROOT/'non_bore_pilot_v1/run_planar_001', ROOT/'repair_gate_v2/runs/planar_001_continuation_v1'):
        if (directory/'release.json').exists():
            frozen.update(read(directory/'release.json')['files'])
    changed = [name for name, checksum in frozen.items() if digest(name) != checksum]
    record = dict(checked=len(frozen), all_unchanged=not changed, mismatches=changed,
        new_live_API_calls=0, new_generations=0, original_runs_not_resumed=True)
    save(HERE/'old_hash_audit.json', record, replace=True)
    print(record)
    if changed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
