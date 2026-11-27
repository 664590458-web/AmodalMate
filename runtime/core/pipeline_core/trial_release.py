"""An immutable local test snapshot for exactly one approved case, never a published release."""
from pathlib import Path
from .storage import digest, object_hash, read, verify_files
from .layout import CHECKOUT, NATIVE

VERSION = 'single_case_trial_v1'
EVIDENCE = ('final_regression', 'reader_tests', 'tagged_behavior', 'cold_rollback', 'startup_contract')


def store():
    return CHECKOUT / 'work/case_trials/versions'


def verify(path, run=None):
    path = Path(path)
    if path.parent != store() or path.resolve() != path:
        raise ValueError('A test snapshot must stay in its dedicated local store')
    record = read(path/'manifest.json')
    if record['version'] != VERSION or path.name != object_hash(record) or record.get('publishable') is not False:
        raise ValueError('Test snapshot identity changed')
    if set(record['evidence']) != set(EVIDENCE):
        raise ValueError('Incomplete case trial evidence')
    scope = record['scope']; batch = Path(scope['batch']); target = Path(scope['run'])
    if not (batch.parent == NATIVE/'batches' and target.parent == NATIVE/'runs' and
            batch.resolve() == batch and target.resolve() == target and (run is None or Path(run) == target)):
        raise ValueError('Test snapshot cannot bind a different run or batch')
    if digest(batch/'plan.json') != scope['plan_sha256'] or digest(target/'inputs.json') != scope['inputs_sha256']:
        raise ValueError('Approved inputs or plan changed')
    plan=read(batch/'plan.json'); spec=read(target/'spec.json')
    if (len(plan['cases']) != 1 or plan['cases'][0]['run_name'] != target.name or plan['cases'][0]['source_split'] != 'train'
            or spec['resource_limits'] != scope['limits'] or spec['evaluation_memory_v1']['manifest_sha256'] != scope['memory_manifest']):
        raise ValueError('Test snapshot only covers the approved single train case and limits')
    for name,h in record['evidence'].items():
        receipt=path/'evidence'/f'{name}.json'
        if digest(receipt) != h:raise ValueError('Trial evidence changed: '+name)
        check=read(receipt)
        if (check.get('passed') is not True or check.get('core_digest')!=object_hash(record['files'])
                or check.get('plan_sha256')!=scope['plan_sha256']):raise ValueError('Trial evidence not applicable: '+name)
    files = record['files']
    actual = {p.relative_to(path).as_posix() for p in (path/'pipeline_core').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if set(files)!=actual or 'pipeline_core/__main__.py' not in files or any(p.is_symlink() for p in path.rglob('*')):
        raise ValueError('Unexpected trial package layout')
    verify_files({str(path/k):v for k,v in files.items()})
    return record
