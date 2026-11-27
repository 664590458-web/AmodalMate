import argparse
from pathlib import Path
import shutil

from config import HERE, SUP, load, read, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    settings = read(parser.parse_args().job)
    root, stage = Path(settings['root']), settings['stage']
    proposal = None
    if settings.get('novel'):
        directory = Path(settings['directory'])
        adaptive = SUP.parent / 'adaptive_repair_v1'
        common = load('common', adaptive / 'common.py')
        common.ROOT = SUP
        sandbox = load('independent_downstream_sandbox', adaptive / 'sandbox.py')
        sandbox.ROOT = adaptive
        execution = sandbox.execute((directory / 'program.py').read_text(), root, directory / 'sandbox')
        save(directory / 'sandbox_context.json', dict(B_mounted=stage in ('repair', 'assembly'),
            GT_mounted=False, credentials_mounted=False, network='isolated',
            note='Explicit mount context supersedes legacy sandbox generic B_mounted field.'))
        if execution['status'] != 'executed':
            raise ValueError('Agent proposal failed in isolated numeric sandbox')
        work = directory / 'sandbox/work'
        if stage in ('candidates', 'assembly'):
            proposal = read(work / ('candidates.json' if stage == 'candidates' else 'poses.json'))
        elif stage == 'repair':
            validator = load('independent_proposed_mesh_validator', adaptive / 'validate.py')
            mesh = validator.checked_mesh(work / 'repaired.npz')
            import numpy as np
            destination = root / 'outputs/stage_repair'
            destination.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination / 'repaired.npz', vertices=mesh.vertices, faces=mesh.faces)
    from worker import setup
    setup(root, stage in ('repair', 'assembly'))
    from mating import assemble, candidates, repair_check
    if stage == 'candidates':
        result = candidates(root, proposal)
    elif stage == 'repair':
        output = root / 'outputs/stage_repair'
        output.mkdir(parents=True, exist_ok=True)
        if not settings.get('novel'):
            shutil.copyfile(root / 'outputs/solid_repair_final/raw.npz', output / 'repaired.npz')
        result = repair_check(root)
        save(output / 'results.json', result, replace=True)
    elif stage == 'assembly':
        result = assemble(root, proposal)
    else:
        raise ValueError('Unexpected stage')
    save(root / 'worker_result.json', dict(completed=True, result=dict(stage=stage,
        passed=result.get('passed'), candidate_count=len(result.get('candidates', [])),
        proposal_independently_checked=True)), replace=True)


if __name__ == '__main__':
    main()
