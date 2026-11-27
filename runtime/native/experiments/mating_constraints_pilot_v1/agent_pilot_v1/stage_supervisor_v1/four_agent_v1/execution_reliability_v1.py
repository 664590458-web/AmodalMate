import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import threading

from common import HERE, SUP, digest, object_hash, read, save
from roundoff_review_v1 import Controller as RoundoffController, Backend as RoundoffBackend, initialize_roundoff
from progress_recovery_v1 import ProgressMixin
from acceptance_timeout_recovery_v1 import acceptance_scope
import reliable_transport_v1


POLICY = 'execution_reliability_v1'
FILES = ('progress_recovery_v1.py', 'reliable_transport_v1.py', 'acceptance_timeout_recovery_v1.py',
    'execution_reliability_v1.py', 'reliability_worker_v1.py', 'run_execution_reliability_v1.py',
    'ops/launch_execution_reliability_v1.py', 'ops/confirmed_execution_reliability_v1.py',
    'protocols/execution_reliability_v1.md')
LOCK = threading.RLock()
INSTRUCTIONS = '''Execution reliability, still four-role v1; this supersedes older no-progress window descriptions. Up to six fresh preparation/coordination actions per verified-evidence window do not consume the unchanged-action count, but are NOT experimental progress. Cached/repeated reads, mere wording changes, task-card edits and failed API actions get no such credit. Eight unchanged actions still ask global to coordinate; global now has four further actions, or eight when it actually consults a specialist, to obtain new evidence or a stage transition. Consultation/advice/resume never reset that window; no unlimited loops. Registered new acceptance code consumes only bounded preparation credit, not verified geometric progress. Model requests may retry transient connection failures, HTTP 408/429/502/503/504/520 and truncated streams up to four total attempts, only before any tool is dispatched; partial calls are discarded. Completed tools/generation are never automatically replayed, uncertain old transactions never restarted, authentication/TLS/terminal model errors are not retried. Read-only authored acceptance may recover a confirmed wall-clock timeout once with 180 seconds instead of 90, bound to the same code/source geometry and remaining original run budget. A completed recovery permits 180 seconds for subsequent batches on that binding, but all measurements, blind frames, negative controls, export checks and global goal review still run. Syntax/output/memory/file-limit failures are not timeouts. Unfinished acceptance means execution incomplete/geometry unassessed, not wrong geometry and never a pass. No collision thresholds, generation counts, total budget or role/GT/B restrictions change.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        sources={name: digest(HERE / name) for name in FILES}, geometry_thresholds_changed=False,
        total_resource_limits_changed=False, automatic_tool_replay=False)


class Backend(RoundoffBackend):
    def execute(self, role, stage, *args, **kwargs):
        if stage != 'assembly':
            return super().execute(role, stage, *args, **kwargs)
        with LOCK, acceptance_scope(self.state.directory, self.state.spec,
                lambda: self.root(self.state.latest('assembly'))):
            return super().execute(role, stage, *args, **kwargs)

    def run_worker(self, root, settings, name='worker'):
        import acceptance_reuse_v1 as reuse
        if settings.get('stage') != 'assembly' or name != 'worker':
            return super().run_worker(root, settings, name)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen execution reliability policy changed')
        original_run = reuse.subprocess.run

        def run(command, *args, **kwargs):
            if len(command) > 3 and Path(command[2]) == HERE / 'acceptance_reuse_worker_v1.py':
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: policy_binding(), 'run_directory': str(self.state.directory),
                    'run_spec_sha256': digest(self.state.directory / 'spec.json')})
                save(job, payload)
                command[2] = str(HERE / 'reliability_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(reuse.subprocess, 'run', run):
            return super().run_worker(root, settings, name)


class Controller(RoundoffController):
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Execution reliability requires an explicitly initialized new run')
        super().__init__(directory)
        self.state.__class__ = type('ReliableMethodState', (ProgressMixin, self.state.__class__), {})
        self.backend = Backend(self.state)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen execution reliability policy changed')
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(dict(
            execution_reliability=dict(stalled_actions=self.state.data['stalled_actions'],
                preparation_used=self.state.data.get('reliability_progress', {}).get('preparation_used', 0),
                preparation_allowance=6, recovery_actions=self.state.data.get('reliability_progress', {}).get('recovery_actions', 0),
                preparation_is_not_experimental_progress=True)))))
        return messages

    def live(self):
        import runtime
        original_load = runtime.load

        def load_transport(name, filename):
            if Path(filename) in (HERE / 'agent_transport_v1.py', SUP / 'slot_slider_independence_v1/agent_transport.py'):
                return SimpleNamespace(Transport=reliable_transport_v1.Transport)
            return original_load(name, filename)

        try:
            with LOCK, patch.object(runtime, 'load', load_transport):
                return super().live()
        except reliable_transport_v1.RequestBudgetExceeded:
            from resource_budget import check, pause
            evidence = check(self.state)
            if evidence:
                pause(self.state, evidence)
            raise
        except reliable_transport_v1.RequestUnavailable:
            self.state.data.update(status='paused_external_service',
                stop_reason='Model request recovery exhausted or nonretryable; no tool was dispatched for this decision',
                execution_failure=dict(category='model_request', geometry_failure=False, automatic_tool_replay=False))
            self.state.commit()
            raise


def initialize_reliability(initializer, *args, **kwargs):
    directory = Path(initialize_roundoff(initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('transactions') or state.get('attempts') or POLICY in spec:
        raise ValueError('New runs only; no historical restart or upgrade')
    spec[POLICY] = policy_binding()
    spec['transport_retry_v1'] = True
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
