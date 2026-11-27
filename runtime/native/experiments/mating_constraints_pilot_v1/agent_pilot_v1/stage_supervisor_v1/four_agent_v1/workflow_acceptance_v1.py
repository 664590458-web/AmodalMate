from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import shutil
import threading
from unittest.mock import patch

from common import HERE, digest, manifest, object_hash, read, save
import acceptance_timeout_recovery_v1 as original
import active_time_v1 as clock
import workflow_metrics_v1 as metrics
import preflight_evidence_repair_v1 as preflight_evidence


ACTIVE = ContextVar('workflow_measurements_active', default=False)
MAX_SECONDS = 180
SLOW_SECONDS = 90
BaseRunner = original.Runner


def preflight(root, proposals, definition, code, directory, **kwargs):
    if not isinstance(proposals, list) or not proposals:
        raise ValueError('Preflight needs a nonempty explicit proposed pose list')
    try:
        return preflight_evidence.preflight(root, proposals[:1], definition, code, directory, **kwargs)
    finally:
        path = Path(directory) / 'report.json'
        if path.exists():
            report = read(path)
            report.update(proposal_count=len(proposals), representative_pose_index=0,
                representative_preflight_only=True, all_selected_and_exported_checks_still_required=True)
            save(path, report)


class Runner(BaseRunner):
    def __call__(self, code, inputs, directory):
        inputs, directory = Path(inputs), Path(directory)
        compile(code, '<registered_acceptance>', 'exec')
        frozen, basis = manifest(inputs), self.basis(code)
        remaining = clock.remaining(self.run_directory)
        if remaining <= 0:
            raise original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
        seconds = min(MAX_SECONDS, remaining)
        directory.mkdir(parents=True, exist_ok=False)
        def warn():
            metrics.update(self.run_directory, 'acceptance_slow_warning', slow_warning_does_not_restart=True)
            print(json.dumps(dict(event='acceptance_slow_execution', seconds=SLOW_SECONDS,
                limit_seconds=seconds, restarted=False)), flush=True)

        timer = threading.Timer(SLOW_SECONDS, warn)
        timer.daemon = True
        timer.start()
        phase = 'acceptance_preflight' if 'acceptance_preflight' in str(directory) else 'acceptance_final'
        try:
            with metrics.span(phase, self.run_directory):
                record = self.execute(code, inputs, directory / 'attempt_0', seconds, remaining < MAX_SECONDS)
        finally:
            timer.cancel()
            timer.join()
        import hashlib
        if record.get('code_sha256') != hashlib.sha256(code.encode()).hexdigest():
            raise ValueError('Executed acceptance program differs from registered code')
        if manifest(inputs) != frozen or self.basis(code) != basis:
            raise ValueError('Acceptance inputs or method changed during execution')
        report = dict(status=record['status'], attempts=[dict(directory=str(directory / 'attempt_0'), **record)],
            execution_count=1, geometry_acceptance=False, timeout_recovered=False,
            single_execution_limit_seconds=seconds, slow_warning_seconds=SLOW_SECONDS)
        save(directory / 'execution.json', report)
        if record['status'] == 'executed':
            if clock.remaining(self.run_directory) <= 0:
                raise original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
            output = directory / 'attempt_0/work/measurements.json'
            if output.is_symlink() or not output.is_file() or output.stat().st_size > 262144:
                raise ValueError('A regular measurements.json up to 256 KiB is required')
            return read(output)
        if record.get('limit_kind') == 'run_budget':
            raise original.AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
        if record.get('limit_kind') == 'wall_timeout':
            raise original.AcceptanceExecutionTimeout('Read-only acceptance exceeded one bounded execution; revise the program, not geometry')
        raise ValueError('Acceptance execution failed without replay: ' + record['status'] + ' ' + record.get('stderr', '')[-1200:])


@contextmanager
def measurement_scope():
    if ACTIVE.get():
        yield
        return
    import authored_acceptance_executor_v1 as executor
    original_measure = executor.measure_batch

    def measure(code, contract, examples, directory, runner=executor.sandbox):
        original_manifest = executor.manifest
        installed = False

        def freeze(inputs):
            nonlocal installed
            if Path(inputs) == Path(directory) / 'input' and not installed:
                target = Path(inputs) / 'v1_measurements.py'
                if target.exists():
                    raise ValueError('Unexpected preexisting numeric helper')
                shutil.copyfile(HERE / 'workflow_measurements_v1.py', target)
                installed = True
            return original_manifest(inputs)

        with patch.object(executor, 'manifest', freeze):
            return original_measure(code, contract, examples, directory, runner=runner)

    token = ACTIVE.set(True)
    try:
        with patch.object(executor, 'measure_batch', measure):
            yield
    finally:
        ACTIVE.reset(token)
