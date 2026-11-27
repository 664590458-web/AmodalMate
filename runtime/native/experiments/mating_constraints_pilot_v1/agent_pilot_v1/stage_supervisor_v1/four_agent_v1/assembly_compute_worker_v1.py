import argparse
from pathlib import Path

from common import digest, manifest, read, save, verify
from assembly_compute_v1 import POLICY, assembly_scope, assemble, policy_binding
import stage_worker


def run(settings):
    if settings.get(POLICY) != policy_binding():
        raise ValueError('Frozen assembly compute policy changed')
    root = Path(settings['root'])
    diagnostic = settings.get('operation') == 'assembly_bundle'
    if not diagnostic and (settings.get('stage') != 'assembly'
            or settings.get('phase') not in ('execute', 'inspect')):
        raise ValueError('Assembly compute requires a bound assembly job')
    protected = {name: checksum for name, checksum in manifest(root).items()
        if name.startswith('inputs/') or name.startswith('outputs/') and not name.startswith('outputs/stage_assembly/')}
    source = settings.get('original_geometry_source')
    if source:
        from original_assembly_v1 import verify_source
        verify_source(root, source)
    preparation = None
    try:
        with assembly_scope(dict(inputs=protected, settings=settings)) as preparation:
            if diagnostic:
                from assembly_diagnostics_v1 import bundle
                result = bundle(root, settings['checks'], settings['use_repaired'])
                save(root / 'diagnosis.json', result)
            elif settings.get('operation') == 'retry_export' and settings['phase'] == 'execute':
                checkpoint_path = root / 'outputs/stage_assembly/search_checkpoint.json'
                if digest(checkpoint_path) != settings['checkpoint_sha256']:
                    raise ValueError('Retry checkpoint differs from the reviewed failed attempt')
                checkpoint = read(checkpoint_path)
                result = assemble(root, checkpoint['proposals'], resume=True)
                save(root / 'worker_result.json', dict(completed=True,
                    result=dict(stage='assembly', passed=result['passed'], independent_validator=True)))
            else:
                stage_worker.main(settings)
        if source and settings.get('phase') == 'inspect':
            path = root / 'inspection/receipt.json'
            receipt = read(path)
            receipt['checks']['original_geometry_source_bound'] = True
            receipt['hard_pass'] = receipt['hard_pass'] is True and all(receipt['checks'].values())
            receipt['original_geometry_source'] = dict(source=source, input_alias_unchanged=True,
                verification='Original native mesh alias, scale, candidates and B verified before and after independent inspection')
            save(path, receipt)
    finally:
        verify(root, protected)
        if source:
            verify_source(root, source)
        if preparation is not None:
            save(root.parent.parent.parent / ('assembly_compute_' + settings.get('phase', 'diagnostic') + '.json'),
                dict(preparation.stats, cache_cleared=not preparation.active))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    settings = read(parser.parse_args().job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise
