import copy
import os
from pathlib import Path
import subprocess

from common import CPU, HERE, digest, object_hash, read, save
from method_memory_v1 import Controller as MethodController, initialize_methods
from acceptance_reuse_v1 import Backend as PreviousBackend
from geometry_preparation_v1 import POLICY as PREPARATION, policy_binding as preparation_binding


POLICY = 'roundoff_review_v1'
FILES = ('roundoff_region_v1.py', 'roundoff_review_v1.py', 'roundoff_worker_v1.py',
    'run_roundoff_review_v1.py', 'ops/launch_roundoff_review_v1.py',
    'ops/confirmed_roundoff_review_v1.py', 'protocols/roundoff_review_v1.md')
INSTRUCTIONS = '''Automatic numerical roundoff review, still four-role v1. Repair execution and independent inspection first run the original approved-region check. Only a failed region check can trigger bounded float32 millimetre/native-unit representation reconciliation. The checker preserves raw measurements, verifies candidate representation, limits conversion displacement by the existing length allowance, rejects vertex mergers/triangle collapse, and reruns the original region test. It never modifies delivered geometry or relaxes collision/contact thresholds. A passed roundoff review needs no new region approval or re-export solely for rounding; continue ordinary repair and assembly review. An unexplained failed check is not a proven numerical error and remains rejected. This is not assembly approval or permission for arbitrary snapping, uniform scaling, missing walls, edits outside the approved region, or changing B. Method-only memory and current evidence requirements remain unchanged.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', raw_check_first=True,
        region_threshold_changed=False, actual_mesh_modified=False,
        instructions_sha256=object_hash(INSTRUCTIONS),
        sources={name: digest(HERE / name) for name in FILES})


class Backend(PreviousBackend):
    def run_worker(self, root, settings, name='worker'):
        if name != 'worker' or settings.get('stage') != 'repair':
            return super().run_worker(root, settings, name)
        binding = self.state.spec.get(POLICY)
        if binding != policy_binding() or not self.state.spec.get('v1_collaboration'):
            raise ValueError('Automatic roundoff review requires frozen new-run policy')
        if self.state.spec.get(PREPARATION) != preparation_binding():
            raise ValueError('Frozen independent preparation policy changed')
        directory = root.parent.parent.parent
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=True, structure_protection_v1=self.state.spec.get('structure_protection_v1', False),
            mm_geometry_prior_v1=self.state.spec.get('mm_geometry_prior_v1', False),
            mm_geometry_reasoning_v1=self.state.spec.get('mm_geometry_reasoning_v1', False),
            global_generation_seed=self.state.spec.get('global_generation_seed'),
            acceptance_profile=self.state.spec.get('acceptance_profile'),
            **{POLICY: binding, PREPARATION: preparation_binding()})
        settings.update(run_spec=str(self.state.directory / 'spec.json'),
            run_spec_sha256=digest(self.state.directory / 'spec.json'),
            length_tolerance_mm=self.state.spec['numerical']['length_tolerance_mm'])
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        phases = ('inspect',) if settings['operation'] == 'reinspect' else ('execute', 'inspect')
        with (directory / (name + '.log')).open('x') as stream:
            for phase in phases:
                job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
                save(job, dict(settings, phase=phase))
                process = subprocess.run([CPU, '-B', str(HERE / 'roundoff_worker_v1.py'), '--job', str(job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if process.returncode:
                    return process.returncode
        return 0


class Controller(MethodController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Roundoff review requires explicitly initialized new run')
        super().__init__(directory)
        self.backend = Backend(self.state)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen roundoff review changed')
        messages = copy.deepcopy(super().snapshot(role))
        if role in ('assembly', 'global'):
            messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages


def initialize_roundoff(initializer, *args, **kwargs):
    def fresh_initializer(*inner_args, **inner_kwargs):
        directory = Path(initializer(*inner_args, **inner_kwargs))
        state = read(directory / 'state.json')
        if state.get('transactions') or state.get('attempts') or POLICY in read(directory / 'spec.json'):
            raise ValueError('New runs only; no historical upgrade')
        return directory
    directory = Path(initialize_methods(fresh_initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
