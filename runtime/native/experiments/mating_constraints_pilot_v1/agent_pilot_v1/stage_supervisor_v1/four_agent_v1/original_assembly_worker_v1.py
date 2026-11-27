import argparse
from pathlib import Path

from common import read, save
from original_assembly_v1 import verify_source
from stage_workflow_v1 import POLICY, policy_binding
import stage_worker


def run(settings):
    if (settings.get('stage') != 'assembly' or settings.get('phase') not in ('execute', 'inspect')
            or settings.get('v1_collaboration') is not True or settings.get(POLICY) != policy_binding()):
        raise ValueError('Original-source worker requires a bound v1 assembly job')
    root = Path(settings['root'])
    source = settings['original_geometry_source']
    verify_source(root, source)
    stage_worker.main(settings)
    verify_source(root, source)
    if settings['phase'] == 'inspect':
        path = root / 'inspection/receipt.json'
        receipt = read(path)
        receipt['checks']['original_geometry_source_bound'] = True
        receipt['hard_pass'] = receipt['hard_pass'] is True and all(receipt['checks'].values())
        receipt['original_geometry_source'] = dict(source=source, input_alias_unchanged=True,
            verification='Original native mesh alias, scale, candidates and B verified before and after independent inspection')
        save(path, receipt)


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
