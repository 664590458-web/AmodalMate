import argparse
import copy
from pathlib import Path

import numpy as np

from common import copy_tree, digest, read, save, verify
from precision_region_recovery_v1 import precision_check, verified_overlay


def inspect(job):
    from adapters import load_A, model_hash
    from geometry_preparation_v1 import inspection_scope
    root = Path(job['root'])
    run = Path(job['run'])
    record = verified_overlay(run)
    source = Path(record['source_root'])
    historical = record['source_attempt']
    verify(source, historical['files'])
    verify(root, {name: checksum for name, checksum in historical['files'].items() if name.startswith(('inputs/', 'outputs/'))})
    region = record['region']
    if model_hash(root) != region['model_hash']:
        raise ValueError('Reinspection model/scale differs')
    original, scale = load_A(root)
    modified, _ = load_A(root, repaired=True)
    print('Independent geometry and precision-region checks started', flush=True)
    if not np.isfinite(modified.vertices).all() or not modified.is_volume:
        raise ValueError('Repair is not a finite oriented closed volume')
    with inspection_scope(dict(run=str(run), source=historical['artifact_hash'], region=record['region_sha256'])):
        checked = precision_check(original, modified, region, model_hash(root), record['length_tolerance_mm'])
    print('Independent precision-region checks completed: ' + str(checked['passed']), flush=True)
    receipt = copy.deepcopy(historical['receipt'])
    receipt.pop('artifact_hash', None)
    receipt['checks'].update(validated_repair=checked['passed'], independent_repair_region=checked['passed'],
        finite_oriented_closed_volume=True)
    receipt['hard_pass'] = all(receipt['checks'].values())
    receipt['evidence'] = dict(checked, B_modified=False, global_scale_changed=False,
        source_attempt=historical['id'], geometry_bytes_unchanged=True,
        historical_failed_results='outputs/stage_repair/results.json', independent_reinspection=True)
    receipt['repair_comparison']['region_check'] = checked
    receipt['repair_comparison']['independent_inspection'] = True
    media = []
    for filename in historical['receipt']['media']:
        relative = Path(filename).relative_to(source)
        if historical['files'].get(str(relative)) != digest(source / relative):
            raise ValueError('Historical view is not bound to the preserved geometry')
        copy_tree(source / relative, root / relative)
        media.append(str(root / relative))
    receipt['media'] = media
    relative = Path(historical['receipt']['repair_comparison']['same_camera_comparison']).relative_to(source)
    receipt['repair_comparison']['same_camera_comparison'] = str(root / relative)
    receipt['precision_inspection'] = dict(source_attempt=historical['id'],
        source_artifact_hash=historical['artifact_hash'], source_region_check=historical['receipt']['repair_comparison']['region_check'],
        geometry_sha256=digest(root / 'outputs/stage_repair/repaired.npz'),
        preserved_images_reused=True, qualitative_review_still_required=True)
    verify(source, historical['files'])
    save(root / 'inspection/precision_reconciliation.json', receipt['evidence'])
    save(root / 'inspection/receipt.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    inspect(read(parser.parse_args().job))
