from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import json
from common import read, save
import unattended_scheduler_v1 as scheduler


def main(argv=None):
    parser = argparse.ArgumentParser(description='Unified fresh-run four-role v1 execution; never upgrades old runs')
    parser.add_argument('mode', choices=('prepare', 'preflight', 'run', 'case', 'host', 'status'))
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'preflight':
        from unattended_preflight_v1 import probe
        result = probe()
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
        parser.error('Explicit --send is required; preparation does not run models')
    if args.mode == 'prepare':
        if not args.config:
            parser.error('--config required')
        return scheduler.prepare(args.config, batch)
    if args.mode == 'case':
        if not args.run_name:
            parser.error('--run-name required')
        return scheduler.case(batch, args.run_name)
    if args.mode == 'host':
        from unattended_services_v1 import host
        return host(batch)
    scheduler.verify_plan(batch)
    if all(row['status'] in scheduler.TERMINAL for row in read(batch / 'queue.json')['cases']):
        return scheduler.publish(batch)
    from unattended_preflight_v1 import probe
    result = probe()
    save(batch / 'preflight.json', result)
    if not result['passed']:
        raise RuntimeError('Preflight failed before any model startup')
    from unattended_services_v1 import ensure
    ensure(batch)
    return scheduler.run_batch(batch)


if __name__ == '__main__':
    main()
