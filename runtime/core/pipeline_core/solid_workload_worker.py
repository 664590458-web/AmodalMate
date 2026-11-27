import argparse
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--delegate', type=Path, required=True)
    args = parser.parse_args()
    root = args.delegate.parent
    package = Path(__file__).resolve().parent
    sys.path[:] = [str(package.parent), str(root), str(root / 'ops'), str(root.parents[1]),
        *(entry for entry in sys.path if Path(entry or '.').resolve() != package)]
    from stability_runtime_bootstrap_v1 import bootstrap
    bootstrap()
    from pipeline_core.storage import read
    from pipeline_core.binding import verify_runtime_binding
    from pipeline_core.solid_workload import enabled, observe
    from pipeline_core import solid_capacity
    from gpu_solid_v1 import validate_job
    if args.delegate != root / 'gpu_solid_worker_v1.py' or args.delegate.resolve() != args.delegate:
        raise PermissionError('Unexpected solid workload delegate')
    run = Path(read(args.job)['run'])
    verify_runtime_binding(run, root)
    spec = read(run / 'spec.json')
    if not enabled(spec):
        raise PermissionError('Solid workload observation is not bound')
    import gpu_solid_core_v1 as core
    import gpu_solid_worker_v1 as worker
    original = core.voxelize

    def voxelize(*values, **options):
        filled, lower, stats = original(*values, **options)
        mesh = values[0] if values else options['mesh']
        observe(job, stats, dict(vertices=len(mesh.vertices), faces=len(mesh.faces)))
        solid_capacity.admission(job, stats)
        return filled, lower, stats

    with solid_capacity.scope(spec), patch.object(core, 'voxelize', voxelize):
        job = validate_job(args.job)
        worker.main(args.job)


if __name__ == '__main__':
    main()
