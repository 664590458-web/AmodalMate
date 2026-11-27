from paths import AGENT, OLD, ROOT, digest, read, save


def main():
    frozen={}
    for case in ('case_034','case_077','case_085'):
        root=OLD/'cases'/case
        frozen.update({str(root/name):checksum for name,checksum in read(root/'frozen_prediction.json')['files'].items()})
    for name in ('agent_release.json','generation_release.json','all_predictions_frozen.json'):
        frozen.update(read(OLD/name)['files'])
    adaptive=AGENT/'adaptive_repair_v1'
    for case in ('case_034','case_085'):
        record=read(adaptive/'cases'/case/'input_freeze.json')
        frozen.update(record['source_files'])
        frozen.update(record['files'])
    previous_count=len(frozen)
    frozen.update(read(adaptive/'final_artifact_freeze.json')['files'])
    mismatches=[filename for filename,checksum in frozen.items() if digest(filename)!=checksum]
    report=dict(previous_audit_count=previous_count,checked=len(frozen),mismatches=mismatches,
        all_unchanged=not mismatches,prediction_received_GT=False)
    save(ROOT/'checks/old_hash_audit.json',report,replace=True)
    print(report)
    if mismatches:
        raise SystemExit(1)


if __name__=='__main__':
    main()
