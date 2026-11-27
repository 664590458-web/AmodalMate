import argparse
from pathlib import Path
import shutil

import numpy as np

from config import SUP, load, read, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = read(parser.parse_args().job)
    root = Path(job['root'])
    from worker import setup
    setup(root, False)
    helper = load('prior_verified_sheet_trial', SUP / 'drawer_housing_v1/sheet_removal_trial_v1/trial.py')
    source = root / 'outputs/G4/raw.npz'
    arrays = np.load(source, allow_pickle=False)
    vertices, faces, mapping, evidence = helper.remove_component(arrays['vertices'], arrays['faces'], job['component_label'])
    output = root / 'outputs/G4/reused_sheet_trial'
    output.mkdir(exist_ok=False)
    shutil.copyfile(source, output / 'before.npz')
    np.savez_compressed(output / 'mapping.npz', **mapping)
    np.savez_compressed(source, vertices=vertices, faces=faces)
    save(output / 'proof.json', evidence)
    save(root / 'outputs/supervisor_trellis_post_edit.json', dict(operation='reuse_prior_named_thin_component_trial',
        proof=evidence, accepted=False, no_new_generation=True, B_used=False, GT_used=False))
    save(root / 'worker_result.json', dict(completed=True, result=evidence), replace=True)


if __name__ == '__main__':
    main()
