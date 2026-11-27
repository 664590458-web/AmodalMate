import copy
import os
from pathlib import Path
import subprocess

from common import CPU, HERE, digest, object_hash, read, save
from key_delivery_v1 import Controller as DeliveryController, initialize_delivery
from authored_acceptance_v1 import Backend as AuthoredBackend
import authored_acceptance_contract_v1 as contract
from assembly_compute_v1 import POLICY as COMPUTE, policy_binding as compute_binding
from assembly_efficiency_v1 import POLICY as EFFICIENT, policy_binding as efficient_binding
from acceptance_reuse_compute_v1 import POLICY


FILES = ('acceptance_reuse_v1.py', 'acceptance_reuse_compute_v1.py', 'acceptance_reuse_worker_v1.py',
    'run_acceptance_reuse_v1.py', 'ops/launch_acceptance_reuse_v1.py',
    'ops/confirmed_acceptance_reuse_v1.py', 'protocols/acceptance_reuse_v1.md')
INSTRUCTIONS = '''Acceptance efficiency, still four-role v1: Before expensive generic assembly checks, when exactly one pose is proposed the host runs your registered measurement program in two blind common coordinate frames. Multiple-pose searches receive syntax preflight only, so an unselected pose cannot veto valid alternatives. This is an executable-program preflight, not assembly approval; positive intervals need not pass yet. Fix path/schema/runtime/frame errors without changing criteria. Read meshes relative to /input, not the sandbox working directory. Final selected/exported geometry, targeted negative controls, fresh two-frame measurements and existing specialist/global reviews remain mandatory. Exact unchanged geometry, B, scale, interfaces, actual proposed poses and validator/runtime binding may reuse successful base numeric/export checks in this same run. Revised measurement programs always execute afresh. Cache reuse is not a new geometry experiment or new approval; no thresholds, mesh precision, protected permissions or generation settings change.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        exact_base_results=True, fresh_authored_acceptance=True, preflight_frames=2,
        scope='same_run_only', storage='attempts/.assembly_base_cache')


class Backend(AuthoredBackend):
    def run_worker(self, root, settings, name='worker'):
        from autonomous import uses_generic
        if (name != 'worker' or settings['stage'] != 'assembly' or settings['operation'] in ('retry_export', 'reinspect')
                or not uses_generic(self.state.spec['attachment_type'], root=root)):
            return super().run_worker(root, settings, name)
        if (self.state.spec.get(POLICY) != policy_binding()
                or self.state.spec.get(EFFICIENT) != efficient_binding()):
            raise ValueError('Frozen acceptance reuse policy changed')
        release = read(self.state.directory / 'release.json')['files']
        for filename, checksum in release.items():
            if digest(filename) != checksum:
                raise ValueError('Frozen runtime changed: ' + filename)
        attempt = self.state.latest('assembly')
        if root != self.root(attempt):
            raise ValueError('Reuse requires the current authorized assembly attempt')
        directory = root.parent.parent.parent
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=True, structure_protection_v1=False,
            acceptance_profile=self.state.spec.get('acceptance_profile'), **{COMPUTE: compute_binding()},
            reuse_runtime=dict(release_sha256=object_hash(release), policy=policy_binding(),
                attachment_type=self.state.spec['attachment_type'], acceptance_profile=self.state.spec.get('acceptance_profile')),
            reuse_attempt=str(directory), reuse_cache=str(self.state.directory / 'attempts/.assembly_base_cache'))
        from assembly_objective_v1 import worker_settings
        settings.update(worker_settings(self.state))
        if contract.required(self.state):
            record, definition, code = contract.method(self.state)
            settings['acceptance_preflight'] = dict(definition=definition, code=code)
        if attempt.get('geometry_source'):
            settings['original_geometry_source'] = attempt['geometry_source']
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        with (directory / (name + '.log')).open('x') as stream:
            for phase in ('execute', 'inspect'):
                job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
                save(job, dict(settings, phase=phase))
                process = subprocess.run([CPU, '-B', str(HERE / 'acceptance_reuse_worker_v1.py'), '--job', str(job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if process.returncode:
                    return process.returncode
        reuse = directory / 'assembly_reuse.json'
        if reuse.exists():
            path = root / 'inspection/receipt.json'
            receipt = read(path)
            receipt['base_geometry_reuse'] = read(reuse)
            save(path, receipt)
        return 0


class Controller(DeliveryController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Acceptance reuse requires explicit new-run initialization')
        super().__init__(directory)
        self.backend = Backend(self.state)

    def snapshot(self, role):
        messages = copy.deepcopy(super().snapshot(role))
        if role in ('assembly', 'global'):
            messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages


def initialize_reuse(initializer, *args, **kwargs):
    directory = Path(initialize_delivery(initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('transactions') or POLICY in spec:
        raise ValueError('New runs only; never upgrade an active or historical run')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
