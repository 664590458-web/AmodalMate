import os
import subprocess

from common import CPU, HERE, save
from runtime import Backend as FrozenBackend
from geometry_preparation_v1 import POLICY, policy_binding


class Backend(FrozenBackend):
    def run_worker(self, root, settings, name='worker'):
        binding = self.state.spec.get(POLICY)
        if binding is not None and binding != policy_binding():
            raise ValueError('Frozen geometry preparation policy changed')
        if (binding is None or name != 'worker' or settings.get('stage') != 'repair'
                or not self.state.spec.get('v1_collaboration')):
            return super().run_worker(root, settings, name)
        directory = root.parent.parent.parent
        job = directory / (name + '_job.json')
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=self.state.spec.get('v1_collaboration', False),
            mm_geometry_prior_v1=self.state.spec.get('mm_geometry_prior_v1', False),
            mm_geometry_reasoning_v1=self.state.spec.get('mm_geometry_reasoning_v1', False),
            structure_protection_v1=self.state.spec.get('structure_protection_v1', False),
            global_generation_seed=self.state.spec.get('global_generation_seed'),
            acceptance_profile=self.state.spec.get('acceptance_profile'))
        settings['phase'] = 'inspect' if settings['operation'] == 'reinspect' else 'execute'
        save(job, settings)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        with (directory / (name + '.log')).open('x') as stream:
            if settings['phase'] == 'execute':
                process = subprocess.run([CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if process.returncode:
                    return process.returncode
            inspection_job = directory / 'inspection_job.json'
            save(inspection_job, dict(settings, phase='inspect', **{POLICY: binding}))
            process = subprocess.run([CPU, '-B', str(HERE / 'inspection_worker_v1.py'), '--job', str(inspection_job)],
                env=environment, stdout=stream, stderr=subprocess.STDOUT)
        return process.returncode
