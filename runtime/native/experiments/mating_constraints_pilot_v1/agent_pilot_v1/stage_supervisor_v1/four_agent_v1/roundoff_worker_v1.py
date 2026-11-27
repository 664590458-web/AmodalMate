import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from common import digest, read, save
from roundoff_region_v1 import check_region
from roundoff_review_v1 import POLICY, policy_binding


def run(settings):
    if settings.get('stage') != 'repair' or settings.get(POLICY) != policy_binding():
        raise ValueError('Frozen repair-only roundoff policy required')
    spec_path = Path(settings['run_spec'])
    if digest(spec_path) != settings['run_spec_sha256']:
        raise ValueError('Frozen run specification changed')
    spec = read(spec_path)
    if (spec.get(POLICY) != settings[POLICY]
            or settings['length_tolerance_mm'] != spec['numerical']['length_tolerance_mm']):
        raise ValueError('Roundoff policy or length allowance differs from run specification')
    root = Path(settings['root'])
    import adapters
    import repair_comparison
    import regions
    import stage_worker
    from inspection_worker_v1 import inspect
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    original_checker = regions.change_check

    def independent_raw(original, modified, proposal, model_hash):
        from inspection_cache_v1 import mesh_check
        return mesh_check('region_raw', original, modified, dict(proposal=proposal, model_hash=model_hash),
            lambda: original_checker(original, modified, proposal, model_hash))

    def checked(original, modified, proposal, model_hash):
        return check_region(original, modified, proposal, model_hash,
            settings['length_tolerance_mm'], scale, checker=independent_raw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(adapters, 'change_check', checked))
        stack.enter_context(patch.object(repair_comparison, 'change_check', checked))
        if settings['phase'] == 'inspect':
            inspect(settings)
        elif settings['phase'] == 'execute':
            stage_worker.main(settings)
        else:
            raise ValueError('Explicit execute or independent inspect phase required')
    if digest(spec_path) != settings['run_spec_sha256'] or settings[POLICY] != policy_binding():
        raise ValueError('Run specification or roundoff checker changed during execution')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    arguments = parser.parse_args()
    settings = read(arguments.job)
    settings['job'] = str(arguments.job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


if __name__ == '__main__':
    main()
