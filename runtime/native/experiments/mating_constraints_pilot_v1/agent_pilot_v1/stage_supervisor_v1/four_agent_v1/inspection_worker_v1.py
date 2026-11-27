import argparse
from pathlib import Path

from common import digest, manifest, object_hash, read, save
from geometry_preparation_v1 import POLICY, inspection_scope, policy_binding
import stage_worker


def identity(settings):
    root = Path(settings['root'])
    paths = [root / name for name in ('outputs/solid_repair_final/raw.npz',
        'outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json')]
    return dict(settings=settings, files={str(path): digest(path) for path in paths},
        inputs=manifest(root / 'inputs'), validators=policy_binding())


def inspect(settings):
    if (settings.get('stage') != 'repair' or settings.get('phase') != 'inspect'
            or settings.get('v1_collaboration') is not True or settings.get(POLICY) != policy_binding()):
        raise ValueError('Preparation reuse is restricted to a frozen independent repair inspection')
    context = identity(settings)
    expected = object_hash(context)
    checkpoint_directory = None
    checkpoint_binding = None
    if settings.get('run_spec'):
        spec_path = Path(settings['run_spec']).resolve()
        root = Path(settings['root']).resolve()
        if spec_path.name != 'spec.json' or not root.is_relative_to(spec_path.parent / 'attempts'):
            raise ValueError('Independent checkpoints require a run-owned inspection workspace')
        checkpoint_directory = spec_path.parent / 'unattended/inspection_checkpoints'
        excluded = {'root', 'job', 'sandbox', 'operation', 'parameters'}
        checkpoint_binding = dict(settings={key: value for key, value in settings.items() if key not in excluded},
            files={str(Path(path).relative_to(root)): checksum for path, checksum in context['files'].items()},
            inputs=context['inputs'], validators=context['validators'])
    preparation = None
    try:
        with inspection_scope(context, checkpoint_directory, checkpoint_binding) as preparation:
            stage_worker.main(settings)
    finally:
        if preparation is not None:
            try:
                unchanged = object_hash(identity(settings)) == expected
            except BaseException:
                preparation.checkpoints.invalidate()
                raise
            if not unchanged:
                preparation.checkpoints.invalidate()
                raise ValueError('Inspection inputs or validator version changed during preparation reuse')
            save(Path(settings['root']).parent.parent.parent / 'geometry_preparation.json',
                dict(preparation.stats, scope_hash=expected, cache_cleared=not preparation.active,
                    role='trusted_independent_inspector', numeric_checks_unchanged=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    arguments = parser.parse_args()
    settings = read(arguments.job)
    settings['job'] = str(arguments.job)
    try:
        inspect(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


if __name__ == '__main__':
    main()
