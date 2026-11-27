import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='One-time consolidated four-role runtime; no new experiments')
    parser.add_argument('mode', choices=('preflight', 'run', 'case', 'status'))
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--authorization', type=Path)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args()
    root, batch = args.source_root.resolve(), args.batch.resolve()
    if not batch.is_relative_to(root / 'batches'):
        parser.error('A bound project batch is required')
    from .binding import release_record, verify_runtime_binding
    from .storage import read, verify_files
    if args.mode in ('preflight', 'case'):
        if not args.run_name:
            parser.error('--run-name required')
        verify_runtime_binding(root / 'runs' / args.run_name, root)
    elif args.mode == 'run':
        manifest = release_record(Path(__file__).resolve().parent.parent)
        verify_files(manifest['baseline_sources'])
    sys.path[:0] = list(map(str, (root, root / 'ops', root / 'selection', root / 'vendor/controller_http', root.parents[1])))
    from stability_runtime_bootstrap_v1 import bootstrap
    bootstrap()
    from .storage import read
    from .batch import verify_batch
    verify_batch(batch)
    if args.mode == 'status':
        print(json.dumps(read(batch / 'queue.json'), ensure_ascii=False, indent=2))
        return
    if args.mode == 'preflight':
        from .binding import verify_runtime_binding
        from .dependencies import verify_startup
        if not args.run_name:
            parser.error('--run-name required')
        directory = root / 'runs' / args.run_name
        verify_runtime_binding(directory, root)
        contract = verify_startup(directory, root)
        print(json.dumps(dict(passed=True, contract=contract.anchor, source_count=len(contract.record['sources']),
            live_requests=False, geometry_executed=False), ensure_ascii=False))
        return
    if not args.send:
        parser.error('Explicit --send required')
    from .runtime import run_case, run_batch
    if args.mode == 'case':
        if not args.run_name:
            parser.error('--run-name required')
        return run_case(root, batch, args.run_name)
    if not args.authorization:
        parser.error('An immutable one-time dispatch authorization is required')
    from .binding import DispatchAuthorization
    return run_batch(root, batch, DispatchAuthorization(args.authorization, root))


if __name__ == '__main__':
    main()
