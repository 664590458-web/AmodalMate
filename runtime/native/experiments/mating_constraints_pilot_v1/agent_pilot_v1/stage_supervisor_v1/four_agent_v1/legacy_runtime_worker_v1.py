from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from pathlib import Path
from unittest.mock import patch

from common import read
from legacy_runtime_recovery_v1 import activation, verify_binding
import stability_runtime_worker_v1 as worker
import reliability_worker_v1


def run(settings):
    directory = Path(settings['run_directory'])
    verify_binding(directory)
    limits = activation(directory)['effective_limits']
    original_read = reliability_worker_v1.read

    def effective_read(path):
        value = original_read(path)
        if Path(path) == directory / 'spec.json':
            value = dict(value, resource_limits=limits)
        return value

    with patch.object(worker, 'verify_binding', verify_binding), patch.object(reliability_worker_v1, 'read', effective_read):
        worker.run(settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    run(settings)


if __name__ == '__main__':
    main()
