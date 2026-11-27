"""Exercise real open hooks in disposable processes; no model warmup or network."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
ROLES = Path('runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1')


def exercise(mode, checkout):
    roles = checkout / ROLES
    lib = checkout / 'runtime/native/experiments/interface_batch_v2/scripts'
    run = roles / 'runs/guard_probe'
    attempt = run / 'attempts/probe'
    case = attempt / 'workspace/cases/test_case'
    other_run = roles / 'runs/other/state.json'
    raw = checkout.parent / 'external_raw/joint_set.json'
    key = checkout / '.env'
    outside = checkout.parent / 'unrelated'
    b_mesh = case / 'inputs/B_full.ply'
    a_observation = case / 'inputs/A_occluded.png'
    score = case / 'scoring_only/truth.json'
    home_key = Path.home() / '.codex/config.toml'
    for p in (raw, key, outside, b_mesh, a_observation, score, other_run, home_key):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('fixture')
    checksum = hashlib.sha256((lib/'joinable_workspace_guard_v1.py').read_bytes()).hexdigest()
    (run/'spec.json').write_text(json.dumps({'case_id': case.name, 'engineering_guard_v1':
                                             {'version':'engineering_guard_v1', 'workspace_guard_sha256':checksum}}))
    (attempt/'worker_job.json').write_text(json.dumps({'root':str(case), 'stage':'cleanup'}))
    os.environ['AMODAL_MATE_DATA_DIR'] = str(raw.parent)
    denied = [raw, key, home_key, score]
    if mode == 'resident':
        sys.path.insert(0, str(roles))
        from resident_generation_v1 import GenerationEngine
        engine = GenerationEngine('mm', roles/'resident_pool_v1/cache')
        engine.current_root = case
        sys.addaudithook(engine.audit)
        denied += [b_mesh, other_run]
    else:
        sys.path.insert(0, str(roles.parent))
        from worker import setup
        allow_b = mode == 'assembly'
        common = setup(case, allow_b)
        common.isolate_prediction(block_b=not allow_b)
        denied += [other_run]
        if not allow_b:
            denied += [b_mesh]
        else:
            assert b_mesh.read_text() == 'fixture'
    for p in denied:
        try:
            p.read_bytes()
        except PermissionError:
            continue
        raise AssertionError(f'Unexpected read access: {p}')
    assert a_observation.read_text() == 'fixture'
    (case/'receipt.json').write_text('ok')
    try:
        outside.write_text('bad')
    except PermissionError:
        return
    raise AssertionError('Worker wrote outside its workspace')


class WorkerPathTests(unittest.TestCase):
    def check_role(self, mode):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            checkout = root/'renamed checkout'
            lib = Path('runtime/native/experiments/interface_batch_v2/scripts')
            files = [lib / n for n in ('common.py', 'joinable_workspace_guard_v1.py', 'worker_paths.py')]
            files += [ROLES.parent / n for n in ('paths.py', 'worker.py')]
            files += [ROLES / n for n in ('common.py', 'resident_generation_v1.py', 'gpu_residency_v1.py',
                                          'resident_protocol_v1.py')]
            for rel in files:
                local = checkout / rel
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / rel, local)
            subprocess.run([sys.executable,'-IB',__file__,mode,str(checkout)],check=True,
                           env={'HOME':str(root/'home'), 'PATH':os.defpath})

    def test_before_handoff(self): self.check_role('cleanup')
    def test_immutable_partner_read(self): self.check_role('assembly')
    def test_resident_generation(self): self.check_role('resident')


if __name__ == '__main__':
    exercise(sys.argv[1],Path(sys.argv[2]))
