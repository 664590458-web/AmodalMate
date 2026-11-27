import copy
import json
from pathlib import Path

from authored_acceptance_v1 import Controller as AuthoredController, initialize_authored
from artifact_retention_v1 import MARKER, compact
from common import HERE, digest, object_hash, read, save
from portable_memory_v1 import PortableMemory


POLICY = 'key_delivery_v1'
FILES = ['artifact_retention_v1.py', 'portable_memory_v1.py', 'key_delivery_v1.py',
    'run_key_delivery_v1.py', 'ops/launch_key_delivery_v1.py', 'ops/confirmed_key_delivery_v1.py']
INSTRUCTIONS = '''Read methods as self-contained role-local methods and library-local programs. Historical case workspaces are not required. Do not search old cases to satisfy memory retrieval; applicability and all numerical parameters must come from current authorized evidence. Compact evidence summaries are historical, never new experimental progress. The host retains MM images, raw and processed TRELLIS geometry/views, adapted A when applicable, final assembly geometry/views, and assessment summaries. Scratch workspaces are removed only after terminal delivery verification; existing execution and review requirements are unchanged.'''


def policy_binding(keep_debug=False):
    return dict(version=POLICY, workflow_version='v1', keep_debug=bool(keep_debug),
        compact_memory_details=True, instructions_sha256=object_hash(INSTRUCTIONS))


class Controller(AuthoredController):
    def __init__(self, directory):
        directory = Path(directory)
        if (directory / MARKER).exists():
            raise ValueError('This run is archived; read delivery/manifest.json rather than resume old workspaces')
        binding = read(directory / 'spec.json').get(POLICY, {})
        if binding != policy_binding(binding.get('keep_debug', False)):
            raise ValueError('Key delivery must be explicitly frozen in a new v1 run')
        super().__init__(directory)

    def memory(self, role):
        return PortableMemory(self.memory_root, role)

    def snapshot(self, role):
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages

    def live(self):
        result = super().live()
        if self.state.data['status'] == 'complete' and not self.state.spec[POLICY]['keep_debug']:
            archive = compact(self.state.directory, already_locked=True)
            print(json.dumps(dict(event='key_artifacts_archived', run=self.state.directory.name,
                verified_files=archive['verified_files'], released_bytes=archive['released_bytes']), ensure_ascii=False), flush=True)
        return result


def initialize_delivery(initializer, *args, keep_debug=False, **kwargs):
    directory = Path(initialize_authored(initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('transactions') or POLICY in spec:
        raise ValueError('New runs only; never silently upgrade an existing run')
    spec[POLICY] = policy_binding(keep_debug)
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
