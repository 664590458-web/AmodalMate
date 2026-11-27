import copy
import shutil

import authored_acceptance_executor_v1 as algorithm
import acceptance_timeout_recovery_v1 as timeout
import workflow_acceptance_v1 as policy


class AcceptanceExecutor:
    def __init__(self, state, root_getter):
        self.state = state
        self.root_getter = root_getter

    def run(self, root, record, contract, code, directory):
        moving, fixed, exported = algorithm.assembly_inputs(root, record)
        runner = Runner(self.state.directory, self.state.spec, self.root_getter)
        result = evaluate(code, contract, moving, fixed, exported, directory, runner=runner)
        result.update(method_id=record['id'], method_version=record['method_version'],
            basis=copy.deepcopy(record['basis']), output_binding=algorithm.output_binding(root))
        return result


class Runner:
    def __init__(self, run_directory, spec, root_getter, execute=timeout.execute_once):
        (self.run_directory, self.spec) = (timeout.Path(run_directory), spec)
        (self.root_getter, self.execute) = (root_getter, execute)

    def basis(self, code):
        root = self.root_getter()
        names = ('outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json', 'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply')
        return timeout.object_hash(dict(program=timeout.object_hash(code), files={name: timeout.digest(root / name) for name in names}))

    def __call__(self, code, inputs, directory):
        (inputs, directory) = (policy.Path(inputs), policy.Path(directory))
        compile(code, '<registered_acceptance>', 'exec')
        (frozen, basis) = (policy.manifest(inputs), self.basis(code))
        remaining = policy.clock.remaining(self.run_directory)
        if remaining <= 0:
            raise policy.original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
        seconds = min(policy.MAX_SECONDS, remaining)
        directory.mkdir(parents=True, exist_ok=False)
        from .numeric_policy import stage_inputs
        execution_inputs = stage_inputs(self.spec, inputs, directory)
        execution_manifest = policy.manifest(execution_inputs)

        def warn():
            policy.metrics.update(self.run_directory, 'acceptance_slow_warning', slow_warning_does_not_restart=True)
            print(policy.json.dumps(dict(event='acceptance_slow_execution', seconds=policy.SLOW_SECONDS, limit_seconds=seconds, restarted=False)), flush=True)
        timer = policy.threading.Timer(policy.SLOW_SECONDS, warn)
        timer.daemon = True
        timer.start()
        phase = 'acceptance_preflight' if 'acceptance_preflight' in str(directory) else 'acceptance_final'
        from .numeric_sandbox import scope as numeric_scope
        try:
            with policy.metrics.span(phase, self.run_directory), numeric_scope(self.spec):
                record = self.execute(code, execution_inputs, directory / 'attempt_0', seconds, remaining < policy.MAX_SECONDS)
        finally:
            timer.cancel()
            timer.join()
        import hashlib
        if record.get('code_sha256') != hashlib.sha256(code.encode()).hexdigest():
            raise ValueError('Executed acceptance program differs from registered code')
        if policy.manifest(inputs) != frozen or self.basis(code) != basis:
            raise ValueError('Acceptance inputs or method changed during execution')
        if policy.manifest(execution_inputs) != execution_manifest:
            raise ValueError('Acceptance helper or staged inputs changed during execution')
        report = dict(status=record['status'], attempts=[dict(directory=str(directory / 'attempt_0'), **record)], execution_count=1, geometry_acceptance=False, timeout_recovered=False, single_execution_limit_seconds=seconds, slow_warning_seconds=policy.SLOW_SECONDS)
        policy.save(directory / 'execution.json', report)
        if record['status'] == 'executed':
            if policy.clock.remaining(self.run_directory) <= 0:
                raise policy.original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
            output = directory / 'attempt_0/work/measurements.json'
            if output.is_symlink() or not output.is_file() or output.stat().st_size > 262144:
                raise ValueError('A regular measurements.json up to 256 KiB is required')
            return policy.read(output)
        if record.get('limit_kind') == 'run_budget':
            raise policy.original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
        if record.get('limit_kind') == 'wall_timeout':
            raise policy.original.AcceptanceExecutionTimeout('Read-only acceptance exceeded one bounded execution; revise the program, not geometry')
        raise ValueError('Acceptance execution failed without replay: ' + record['status'] + ' ' + record.get('stderr', '')[-1200:])


def measure_batch(code, contract, examples, directory, runner):
    generator = algorithm.np.random.default_rng(algorithm.secrets.randbits(64))
    (rotation, unused) = algorithm.np.linalg.qr(generator.normal(size=(3, 3)))
    rotation[:, 0] *= algorithm.np.linalg.det(rotation)
    translation = generator.normal(size=3) * 10
    inputs = directory / 'input'
    inputs.mkdir(parents=True, exist_ok=False)
    (lookup, requests) = ({}, [])
    for index in generator.permutation(len(examples)):
        row = examples[index]
        identity = algorithm.secrets.token_hex(12)
        lookup[identity] = row
        request = dict(id=identity)
        for side in ('A', 'B'):
            mesh = row[side]
            filename = identity + '_' + side + '.npz'
            algorithm.np.savez(inputs / filename, vertices=mesh.vertices @ rotation.T + translation, faces=mesh.faces)
            request[side] = filename
        requests.append(request)
    algorithm.save(inputs / 'request.json', dict(schema='agent_acceptance_measurements_v1', units='mm', parameters=contract['parameters'], requirements=[dict(id=row['id'], unit=row['unit']) for row in contract['requirements']], cases=requests))
    helper = inputs / 'v1_measurements.py'
    if helper.exists():
        raise ValueError('Unexpected preexisting numeric helper')
    shutil.copyfile(policy.HERE / 'workflow_measurements_v1.py', helper)
    frozen = algorithm.manifest(inputs)
    output = runner(code, inputs, directory / 'sandbox')
    algorithm.verify(inputs, frozen)
    if algorithm.manifest(inputs) != frozen:
        raise ValueError('Read-only measurement inputs changed')
    result = algorithm.measurements(output, lookup, contract)
    algorithm.save(directory / 'host_evaluation.json', result)
    return result


def evaluate(code, contract, moving, fixed, exported, directory, runner=algorithm.sandbox):
    contract = algorithm.definition(contract)
    examples = algorithm.cases(moving, fixed, exported, contract)
    batches = [measure_batch(code, contract, examples, directory / ('batch_%d' % index), runner) for index in range(2)]
    repeatability = algorithm.compare_repeatability(batches[0], batches[1])
    deterministic = repeatability['passed']
    positive = all((value['passed'] for batch in batches for label in ('selected', 'exported') for value in batch[label].values()))
    controls = {example['id']: all((not batch[example['id']][key]['passed'] for batch in batches for key in example['violates'])) for example in contract['counterexamples']}
    result = dict(passed=bool(positive and deterministic and all(controls.values())), current_and_exported_pass=positive, targeted_controls=controls, deterministic_and_frame_invariant=bool(deterministic), repeatability=repeatability, measurements=batches[0], repeat_measurements=batches[1], execution_count=2, algorithm_independently_proven=False, limitation='Agent-authored measurements rerun in isolation, not proof of complete mechanical semantics; global goal coverage review required.')
    algorithm.save(directory / 'evaluation.json', result)
    return result
