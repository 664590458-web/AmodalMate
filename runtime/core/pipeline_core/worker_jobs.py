def base(self, root, settings, name, launch):
    directory = root.parent.parent.parent
    job = directory / (name + '_job.json')
    settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'], v1_collaboration=self.state.spec.get('v1_collaboration', False), mm_geometry_prior_v1=self.state.spec.get('mm_geometry_prior_v1', False), mm_geometry_reasoning_v1=self.state.spec.get('mm_geometry_reasoning_v1', False), structure_protection_v1=self.state.spec.get('structure_protection_v1', False), global_generation_seed=self.state.spec.get('global_generation_seed'), acceptance_profile=self.state.spec.get('acceptance_profile'), cleanup_proxy_gpu=self.state.spec.get('gpu'))
    from assembly_objective_v1 import worker_settings
    settings.update(worker_settings(self.state))
    if settings['stage'] == 'assembly':
        from .assembly_display import enabled as display_enabled
        if display_enabled(self.state):
            attempt = self.state.latest('assembly')
            if name == 'worker' and attempt is None:
                raise ValueError('Assembly execution or inspection requires a current assembly attempt')
            if attempt and attempt.get('geometry_source'):
                settings['original_geometry_source'] = attempt['geometry_source']
    separate_inspection = name == 'worker'
    if separate_inspection:
        settings['phase'] = 'inspect' if settings['operation'] == 'reinspect' else 'execute'
    self.services.base.save(job, settings)
    environment = dict(self.services.base.os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
    for key in list(environment):
        if any((token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))):
            environment.pop(key)
    command = [self.services.base.CPU, '-B', str(self.services.base.HERE / 'stage_worker.py'), '--job', str(job)]
    if settings['stage'] in ('mm', 'trellis', 'cleanup') and settings['operation'] == 'default':
        command[0] = environment['AMODAL_MATE_MM_PYTHON' if settings['stage'] == 'mm' else 'AMODAL_MATE_TRELLIS_PYTHON']
        if self.state.spec.get('gpu') is None:
            raise ValueError('Generation requires explicit unused GPU assignment')
        environment['CUDA_VISIBLE_DEVICES'] = str(self.state.spec['gpu'])
    with (directory / (name + '.log')).open('x') as stream:
        process = launch(command, env=environment, stdout=stream, stderr=self.services.base.subprocess.STDOUT)
        if process.returncode == 0 and separate_inspection and (settings['phase'] == 'execute'):
            inspection_job = directory / 'inspection_job.json'
            self.services.base.save(inspection_job, dict(settings, phase='inspect'))
            process = launch([self.services.base.CPU, '-B', str(self.services.base.HERE / 'stage_worker.py'), '--job', str(inspection_job)], env=environment, stdout=stream, stderr=self.services.base.subprocess.STDOUT)
    return process.returncode


def repair(self, root, settings, name, launch):
    binding = self.state.spec.get(self.services.roundoff.POLICY)
    if binding != self.services.roundoff.policy_binding() or not self.state.spec.get('v1_collaboration'):
        raise ValueError('Automatic roundoff review requires frozen new-run policy')
    if self.state.spec.get(self.services.roundoff.PREPARATION) != self.services.roundoff.preparation_binding():
        raise ValueError('Frozen independent preparation policy changed')
    directory = root.parent.parent.parent
    settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'], v1_collaboration=True, structure_protection_v1=self.state.spec.get('structure_protection_v1', False), mm_geometry_prior_v1=self.state.spec.get('mm_geometry_prior_v1', False), mm_geometry_reasoning_v1=self.state.spec.get('mm_geometry_reasoning_v1', False), global_generation_seed=self.state.spec.get('global_generation_seed'), acceptance_profile=self.state.spec.get('acceptance_profile'), **{self.services.roundoff.POLICY: binding, self.services.roundoff.PREPARATION: self.services.roundoff.preparation_binding()})
    settings.update(run_spec=str(self.state.directory / 'spec.json'), run_spec_sha256=self.services.roundoff.digest(self.state.directory / 'spec.json'), length_tolerance_mm=self.state.spec['numerical']['length_tolerance_mm'])
    environment = dict(self.services.roundoff.os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
    for key in list(environment):
        if any((token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))):
            environment.pop(key)
    phases = ('inspect',) if settings['operation'] == 'reinspect' else ('execute', 'inspect')
    with (directory / (name + '.log')).open('x') as stream:
        for phase in phases:
            job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
            self.services.roundoff.save(job, dict(settings, phase=phase))
            process = launch([self.services.roundoff.CPU, '-B', str(self.services.roundoff.HERE / 'roundoff_worker_v1.py'), '--job', str(job)], env=environment, stdout=stream, stderr=self.services.roundoff.subprocess.STDOUT)
            if process.returncode:
                return process.returncode
    return 0


def reuse(self, root, settings, name, launch):
    from autonomous import uses_generic
    if self.state.spec.get(self.services.reuse.POLICY) != self.services.reuse.policy_binding() or self.state.spec.get(self.services.reuse.EFFICIENT) != self.services.reuse.efficient_binding():
        raise ValueError('Frozen acceptance reuse policy changed')
    release = self.services.reuse.read(self.state.directory / 'release.json')['files']
    for (filename, checksum) in release.items():
        if self.services.reuse.digest(filename) != checksum:
            raise ValueError('Frozen runtime changed: ' + filename)
    attempt = self.state.latest('assembly')
    if root != self.root(attempt):
        raise ValueError('Reuse requires the current authorized assembly attempt')
    directory = root.parent.parent.parent
    settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'], v1_collaboration=True, structure_protection_v1=False, acceptance_profile=self.state.spec.get('acceptance_profile'), **{self.services.reuse.COMPUTE: self.services.reuse.compute_binding()}, reuse_runtime=dict(release_sha256=self.services.reuse.object_hash(release), policy=self.services.reuse.policy_binding(), attachment_type=self.state.spec['attachment_type'], acceptance_profile=self.state.spec.get('acceptance_profile')), reuse_attempt=str(directory), reuse_cache=str(self.state.directory / 'attempts/.assembly_base_cache'))
    from assembly_objective_v1 import worker_settings
    settings.update(worker_settings(self.state))
    if self.services.reuse.contract.required(self.state):
        (record, definition, code) = self.services.reuse.contract.method(self.state)
        settings['acceptance_preflight'] = dict(definition=definition, code=code)
    if attempt.get('geometry_source'):
        settings['original_geometry_source'] = attempt['geometry_source']
    environment = dict(self.services.reuse.os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
    for key in list(environment):
        if any((token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))):
            environment.pop(key)
    with (directory / (name + '.log')).open('x') as stream:
        for phase in ('execute', 'inspect'):
            job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
            self.services.reuse.save(job, dict(settings, phase=phase))
            process = launch([self.services.reuse.CPU, '-B', str(self.services.reuse.HERE / 'acceptance_reuse_worker_v1.py'), '--job', str(job)], env=environment, stdout=stream, stderr=self.services.reuse.subprocess.STDOUT)
            if process.returncode:
                return process.returncode
    reuse = directory / 'assembly_reuse.json'
    if reuse.exists():
        path = root / 'inspection/receipt.json'
        receipt = self.services.reuse.read(path)
        receipt['base_geometry_reuse'] = self.services.reuse.read(reuse)
        self.services.reuse.save(path, receipt)
    return 0


def assembly(self, root, settings, name, launch):
    diagnostic = name == 'diagnostic' and (settings.get('parameters') or {}).get('bundle') == 'assembly_health_v1'
    if self.state.spec.get(self.services.assembly.POLICY) != self.services.assembly.policy_binding():
        raise ValueError('Frozen assembly efficiency policy changed')
    settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'], v1_collaboration=True, structure_protection_v1=False, acceptance_profile=self.state.spec.get('acceptance_profile'), **{self.services.assembly.COMPUTE: self.services.assembly.compute_binding()})
    from assembly_objective_v1 import worker_settings
    settings.update(worker_settings(self.state))
    if diagnostic:
        settings.update(operation='assembly_bundle', checks=settings['parameters']['checks'], use_repaired=settings['parameters']['use_repaired'])
        phases = ['diagnostic']
    else:
        attempt = self.state.latest('assembly')
        if root != self.root(attempt):
            raise ValueError('Assembly worker requires the current attempt workspace')
        if attempt.get('geometry_source'):
            settings['original_geometry_source'] = attempt['geometry_source']
        phases = ['inspect'] if settings['operation'] == 'reinspect' else ['execute', 'inspect']
    environment = dict(self.services.assembly.os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
    for key in list(environment):
        if any((token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))):
            environment.pop(key)
    directory = root.parent.parent.parent
    with (directory / (name + '.log')).open('x') as stream:
        for phase in phases:
            job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
            self.services.assembly.save(job, dict(settings, phase=phase))
            process = launch([self.services.assembly.CPU, '-B', str(self.services.assembly.HERE / 'assembly_compute_worker_v1.py'), '--job', str(job)], env=environment, stdout=stream, stderr=self.services.assembly.subprocess.STDOUT)
            if process.returncode:
                return process.returncode
    return 0


def original(self, root, settings, name, launch):
    attempt = self.state.latest('assembly')
    if root != self.root(attempt):
        raise ValueError('Original inspection must belong to the current assembly attempt')
    from stage_workflow_v1 import POLICY, policy_binding
    if self.state.spec.get(POLICY) != policy_binding():
        raise ValueError('Frozen stage workflow policy changed')
    directory = root.parent.parent.parent
    settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'], v1_collaboration=True, structure_protection_v1=self.state.spec.get('structure_protection_v1', False), acceptance_profile=self.state.spec.get('acceptance_profile'), original_geometry_source=attempt['geometry_source'], **{POLICY: self.state.spec[POLICY]})
    environment = dict(self.services.original.os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
    for key in list(environment):
        if any((token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD'))):
            environment.pop(key)
    phases = ['inspect'] if settings['operation'] == 'reinspect' else ['execute', 'inspect']
    with (directory / (name + '.log')).open('x') as stream:
        for phase in phases:
            job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
            self.services.original.save(job, dict(settings, phase=phase))
            process = launch([self.services.original.CPU, '-B', str(self.services.original.HERE / 'original_assembly_worker_v1.py'), '--job', str(job)], env=environment, stdout=stream, stderr=self.services.original.subprocess.STDOUT)
            if process.returncode:
                return process.returncode
    return 0
