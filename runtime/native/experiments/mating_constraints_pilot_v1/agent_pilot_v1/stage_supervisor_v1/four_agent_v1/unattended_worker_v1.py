from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
from unittest.mock import patch

from common import HERE, digest, read
from unattended_policy_v1 import verify_binding


@contextmanager
def measurement_scope():
    import authored_acceptance_executor_v1 as executor
    original = executor.measure_batch

    def measure(code, contract, examples, directory, runner=executor.sandbox):
        original_manifest = executor.manifest
        installed = False

        def freeze(inputs):
            nonlocal installed
            if Path(inputs) == Path(directory) / 'input' and not installed:
                target = Path(inputs) / 'v1_measurements.py'
                source = HERE / 'unattended_measurements_v1.py'
                if target.exists():
                    raise ValueError('Unexpected preexisting numeric helper')
                shutil.copyfile(source, target)
                installed = True
            return original_manifest(inputs)

        with patch.object(executor, 'manifest', freeze):
            return original(code, contract, examples, directory, runner=runner)

    with patch.object(executor, 'measure_batch', measure):
        yield


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--delegate', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--job-sha256', required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args(argv)
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent:
        raise RuntimeError('Worker parent changed before execution')
    verify_binding(args.run)
    release = read(args.run / 'release.json')['files']
    if (args.delegate.parent != HERE or args.delegate.is_symlink()
            or args.delegate == Path(__file__) or str(args.delegate) not in release
            or digest(args.delegate) != release[str(args.delegate)]):
        raise PermissionError('Only an unchanged frozen worker may be delegated')
    if args.job != args.job.resolve() or not args.job.is_relative_to(args.run) or digest(args.job) != args.job_sha256:
        raise ValueError('Managed worker job changed')
    with measurement_scope(), patch.object(sys, 'argv', [str(args.delegate), '--job', str(args.job)]):
        runpy.run_path(str(args.delegate), run_name='__main__')


if __name__ == '__main__':
    main()
