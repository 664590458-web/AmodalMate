import argparse
from pathlib import Path

from common import digest, read, save
from execution_reliability_v1 import POLICY, policy_binding
from acceptance_timeout_recovery_v1 import acceptance_scope
import acceptance_reuse_worker_v1 as original


def run(settings):
    if settings.get(POLICY) != policy_binding() or settings.get('stage') != 'assembly':
        raise ValueError('Bound assembly execution reliability policy required')
    directory = Path(settings['run_directory'])
    if not Path(settings['root']).resolve().is_relative_to((directory / 'attempts').resolve()):
        raise ValueError('Acceptance worker must use this run attempt workspace')
    spec_path = directory / 'spec.json'
    if digest(spec_path) != settings['run_spec_sha256']:
        raise ValueError('Frozen run specification changed')
    spec = read(spec_path)
    if spec.get(POLICY) != policy_binding():
        raise ValueError('Frozen execution recovery code changed')
    with acceptance_scope(directory, spec, lambda: Path(settings['root'])):
        original.run(settings)
    if digest(spec_path) != settings['run_spec_sha256'] or settings[POLICY] != policy_binding():
        raise ValueError('Recovery sources changed during execution')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    settings = read(parser.parse_args().job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


if __name__ == '__main__':
    main()
