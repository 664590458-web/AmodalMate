import argparse
from pathlib import Path

from common import digest, read, save
from stability_reliability_v1 import POLICY, policy_binding
import stability_mm_colors_v1
import stability_preflight_v1
import stability_solid_v1


def run(settings):
    directory, root = Path(settings['run_directory']), Path(settings['root'])
    spec = directory / 'spec.json'
    if (settings.get(POLICY) != policy_binding() or digest(spec) != settings['run_spec_sha256']
            or read(spec).get(POLICY) != policy_binding()
            or not root.resolve().is_relative_to((directory / 'attempts').resolve())):
        raise ValueError('Bound new-run stability worker required')
    with stability_mm_colors_v1.scope(), stability_preflight_v1.scope(directory), stability_solid_v1.scope():
        if settings['stability_original_worker'] == 'reliability_worker_v1.py':
            import reliability_worker_v1
            reliability_worker_v1.run(settings)
        elif settings['stability_original_worker'] == 'stage_worker.py':
            import stage_worker
            stage_worker.main(settings)
        else:
            raise ValueError('Unexpected stability worker delegate')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


if __name__ == '__main__':
    main()
