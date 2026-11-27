from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import json
from common import read, save
import workflow_runtime_v1 as runtime
import workflow_queue_v1 as queue
import resident_pool_v1 as resident_pool
import resident_pool_queue_v1 as resident_queue


def case(batch, name):
    runtime.fresh.scheduler.case(batch, name)
    directory = ROOT / 'runs' / name
    path = directory / 'workflow/delivery.json'
    if path.exists() and (directory / 'storage_archive.json').exists():
        record = read(path)
        if (record['status'] != 'complete'
                and all(record['steps'].get(key, {}).get('status') == 'complete' for key in ('certify', 'publish_memory', 'usage'))):
            from artifact_retention_v1 import verify_delivery
            verify_delivery(directory, read(directory / 'delivery/manifest.json'))
            record['steps']['archive'] = dict(status='complete')
            record.update(status='complete', recovered_after_archive=True)
            save(path, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Unified four-role v1: continuous single-case execution, structured actions and local recovery')
    parser.add_argument('mode', choices=('prepare', 'preflight', 'run', 'case', 'host', 'status', 'pool-status'))
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'pool-status':
        print(json.dumps(resident_pool.status(), ensure_ascii=False, indent=2))
        return
    if args.mode == 'preflight':
        from unattended_preflight_v1 import probe
        result = probe()
        result['workflow'] = dict(version=runtime.policy.POLICY, structured_actions=True,
            settings=runtime.policy.settings(), resource_defaults=runtime.policy.RESOURCE_DEFAULTS,
            geometry_thresholds_changed=False)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result['passed']:
            raise SystemExit(1)
        return result
    if not args.batch or not args.batch.resolve().is_relative_to(ROOT / 'batches'):
        parser.error('A project-local batch is required')
    batch = args.batch.resolve()
    if args.mode == 'status':
        print(json.dumps(read(batch / 'progress.json'), ensure_ascii=False, indent=2))
        return
    if not args.send:
        parser.error('Explicit --send required')
    if args.mode == 'prepare':
        if not args.config:
            parser.error('--config required')
        return runtime.prepare(args.config, batch)
    plan = runtime.verify_batch(batch)
    with runtime.runtime_scope(plan[runtime.policy.POLICY]['settings']):
        if args.mode == 'host':
            return runtime.fresh.services.ensure(batch)
        if args.mode == 'case':
            if not args.run_name:
                parser.error('--run-name required')
            resident_queue.require_active(batch, child=True)
            return case(batch, args.run_name)
        if all(row['status'] in queue.TERMINAL for row in read(batch / 'queue.json')['cases']):
            queue.deliver_report(batch)
            return queue.publish(batch)
        with resident_queue.turn(batch):
            from unattended_preflight_v1 import probe
            result = probe()
            save(batch / 'preflight.json', result)
            if not result['passed']:
                raise RuntimeError('Preflight failed before any model startup')
            runtime.fresh.services.ensure(batch)
            from workflow_resources_v1 import run_batch
            return run_batch(batch, queue.run_batch)


if __name__ == '__main__':
    main()
