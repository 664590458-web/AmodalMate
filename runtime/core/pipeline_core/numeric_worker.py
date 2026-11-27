import argparse
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--delegate', type=Path, required=True)
    parser.add_argument('--preflight-job', type=Path)
    parser.add_argument('--job-sha256')
    args, unused = parser.parse_known_args()
    root = args.delegate.parent
    package = Path(__file__).resolve().parent
    sys.path[:] = [str(package.parent), str(root), str(root / 'ops'), str(root.parents[1]),
        *(entry for entry in sys.path if Path(entry or '.').resolve() != package)]
    from stability_runtime_bootstrap_v1 import bootstrap
    bootstrap()
    from pipeline_core.binding import verify_runtime_binding
    from pipeline_core.storage import read
    from pipeline_core.numeric_policy import enabled
    from pipeline_core import numeric_sandbox
    verify_runtime_binding(args.run, root)
    spec = read(args.run / 'spec.json')
    from pipeline_core import solid_workload, solid_preparation, solid_preparation_worker, solid_authored, agent_quality
    if not enabled(spec) and not numeric_sandbox.enabled(spec) and not solid_workload.enabled(spec) and not solid_preparation.enabled(spec) and not agent_quality.enabled(spec):
        raise ValueError('Numeric worker requires explicit frozen authorization')
    if args.preflight_job is not None:
        from pipeline_core.engineering_preflight import wrapped_probe
        wrapped_probe(args.run, root, args.preflight_job, args.job_sha256)
        return
    import workflow_acceptance_v1
    import workflow_worker_v1
    from pipeline_core.acceptance import Runner
    with numeric_sandbox.scope(spec), solid_workload.scope(spec), solid_preparation_worker.scope(spec), solid_authored.scope(spec), agent_quality.worker_scope(spec), patch.object(workflow_acceptance_v1, 'Runner', Runner):
        workflow_worker_v1.main()


if __name__ == '__main__':
    main()
