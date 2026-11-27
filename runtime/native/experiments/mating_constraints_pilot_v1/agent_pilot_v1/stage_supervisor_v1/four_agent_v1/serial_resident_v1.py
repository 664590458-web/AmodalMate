import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import CPU, HERE, digest, object_hash, read, save
from execution_reliability_v1 import Backend as ReliableBackend, Controller as ReliableController, LOCK
from resident_protocol_v1 import POLICY, receive, request


FILES = ('serial_resident_v1.py', 'resident_generation_v1.py', 'resident_protocol_v1.py', 'ops/serial_batch_v1.py')


def bind_run(directory, batch, endpoints, devices):
    directory = Path(directory)
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('attempts') or state.get('transactions') or POLICY in spec:
        raise ValueError('Resident binding is for fresh runs only')
    spec[POLICY] = dict(batch=str(batch), plan_sha256=digest(Path(batch) / 'plan.json'),
        endpoints=endpoints, devices=devices, model_cache_only=True, independent_inspection=True)
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for filename in FILES:
        release['files'][str(HERE / filename)] = digest(HERE / filename)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)


class Backend(ReliableBackend):
    def run_worker(self, root, settings, name='worker'):
        binding = self.state.spec.get(POLICY)
        if not binding or settings.get('stage') not in ('mm', 'trellis') or settings.get('operation') != 'default':
            return super().run_worker(root, settings, name)
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if len(command) > 3 and Path(command[2]) == HERE / 'stage_worker.py':
                job = Path(command[-1])
                payload = read(job)
                if payload.get('phase') == 'execute' and payload.get('stage') in ('mm', 'trellis'):
                    command = [CPU, '-B', str(HERE / 'serial_resident_v1.py'), '--job', str(job),
                        '--endpoint', binding['endpoints'][payload['stage']]]
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class Controller(ReliableController):
    def __init__(self, directory):
        super().__init__(directory)
        binding = self.state.spec.get(POLICY)
        if not binding or digest(Path(binding['batch']) / 'plan.json') != binding['plan_sha256']:
            raise ValueError('Missing or changed frozen batch plan')
        self.backend = Backend(self.state)

    def execute(self, role, action, args):
        print(json.dumps(dict(role=role, action=action, stage=self.state.next_stage(), event='starting')), flush=True)
        result = super().execute(role, action, args)
        print(json.dumps(dict(role=role, action=action, stage=self.state.next_stage(),
            status=self.state.data['status'], event='finished')), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--endpoint', required=True)
    args = parser.parse_args()
    result = request(args.endpoint, dict(operation='generate', job=str(args.job.resolve()), sha256=digest(args.job)))
    print(json.dumps(result), flush=True)
    if not result.get('completed'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
