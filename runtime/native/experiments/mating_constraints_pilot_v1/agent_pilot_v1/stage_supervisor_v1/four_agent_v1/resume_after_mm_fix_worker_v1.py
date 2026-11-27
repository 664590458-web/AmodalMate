from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

from common import digest, read
import legacy_runtime_recovery_v1 as legacy
import reliability_worker_v1
import resume_after_mm_fix_v1 as recovery


def run(settings):
    directory = Path(settings['run_directory'])
    active = recovery.activation(directory)
    if (settings.get(recovery.POLICY) != recovery.binding()
            or settings.get('bounded_resume_activation_sha256') != digest(recovery.record_directory(directory) / 'activation.json')
            or settings.get('bounded_resume_delegate') not in recovery.WORKERS):
        raise ValueError('Bounded continuation worker binding changed')
    original_read = reliability_worker_v1.read
    original_activation = legacy.activation

    def effective_read(path):
        value = original_read(path)
        if Path(path) == directory / 'spec.json':
            value = dict(value, resource_limits=active['effective_limits'])
        return value

    def effective_activation(path):
        previous = original_activation(path)
        if Path(path) == directory:
            return dict(previous, effective_limits=active['effective_limits'])
        return previous

    delegate = importlib.import_module(settings['bounded_resume_delegate'][:-3])
    with patch.object(reliability_worker_v1, 'read', effective_read), patch.object(legacy, 'activation', effective_activation):
        with patch.object(delegate, 'activation', effective_activation, create=True):
            delegate.run(settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    run(settings)


if __name__ == '__main__':
    main()
