from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from pathlib import Path
from unittest.mock import patch

from common import read
from mm_review_efficiency_v1 import POLICY, verify_binding
from mm_review_geometry_v1 import scope


def run(settings):
    directory = Path(settings['run_directory'])
    if settings.get(POLICY) != verify_binding(directory) or settings.get('stage') != 'mm':
        raise ValueError('Bound MM-only review worker required')
    delegate = settings.get('mm_review_delegate')
    import stability_runtime_worker_v1 as original
    if delegate == 'stability_runtime_worker_v1.py':
        from stability_runtime_worker_v1 import run as execute
        directory, root = original.validate(settings)
    elif delegate == 'legacy_runtime_worker_v1.py':
        from legacy_runtime_worker_v1 import run as execute
        from legacy_runtime_recovery_v1 import verify_binding as verify_legacy
        with patch.object(original, 'verify_binding', verify_legacy):
            directory, root = original.validate(settings)
    else:
        raise ValueError('Unknown bound MM worker delegate')
    execution = root.parents[2] / 'sandbox/execution.json'
    execution_record = read(execution) if (settings.get('phase') == 'inspect'
        and execution.is_file() and not execution.is_symlink()
        and execution.resolve().is_relative_to(root.parents[2]) and execution.stat().st_size <= 1024 * 1024) else None
    with scope(execution_record):
        execute(settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    run(settings)


if __name__ == '__main__':
    main()
