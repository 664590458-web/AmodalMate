from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

from common import digest, read
import legacy_runtime_recovery_v1 as legacy
import reliability_worker_v1
import workflow_resilience_v1 as policy


def run(settings):
    directory = Path(settings['run_directory'])
    active = policy.activation(directory)
    if (settings.get(policy.POLICY) != policy.policy_binding()
            or settings.get('resilience_activation_sha256') != digest(policy.record_directory(directory) / 'activation.json')
            or settings.get('resilience_delegate') not in policy.previous_recovery.WORKERS):
        raise ValueError('Resilience worker binding changed')
    original_read = reliability_worker_v1.read
    original_activation = legacy.activation

    def effective_read(path):
        value = original_read(path)
        return dict(value, resource_limits=active['effective_limits']) if Path(path) == directory / 'spec.json' else value

    def effective_activation(path):
        value = original_activation(path)
        return dict(value, effective_limits=active['effective_limits']) if Path(path) == directory else value

    delegate = importlib.import_module(settings['resilience_delegate'][:-3])
    with patch.object(reliability_worker_v1, 'read', effective_read), patch.object(legacy, 'activation', effective_activation), \
            patch.object(delegate, 'activation', effective_activation, create=True):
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
