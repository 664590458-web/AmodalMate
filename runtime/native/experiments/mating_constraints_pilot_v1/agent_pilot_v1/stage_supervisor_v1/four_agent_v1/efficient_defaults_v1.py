from pathlib import Path

from common import HERE, digest, object_hash, read, save
from geometry_consistency_v1 import Controller as GeometryController
from geometry_consistency_v1 import POLICY as GEOMETRY_POLICY, initialize_current, policy_binding
from geometry_preparation_v1 import POLICY as PREPARATION_POLICY, policy_binding as preparation_binding
from preparation_backend_v1 import Backend as PreparationBackend
from state import State
from workflow_efficiency_v1 import EfficiencyMixin, INSTRUCTIONS, POLICY


ENTRY_POLICY = 'efficient_entry_v1'
ENTRY_BINDING = dict(workflow_version='v1', controller='efficient_defaults_v1.Controller')


def efficiency_binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS))


class Controller(EfficiencyMixin, GeometryController):
    def __init__(self, directory):
        super().__init__(directory)
        if (self.state.spec.get(ENTRY_POLICY) != ENTRY_BINDING
                or self.state.spec.get(POLICY) != efficiency_binding()
                or self.state.spec.get(GEOMETRY_POLICY) != policy_binding()):
            raise ValueError('Use this controller only for new efficient_entry_v1 runs; historical/custom runs retain their frozen entrypoint')
        if PREPARATION_POLICY in self.state.spec:
            if self.state.spec[PREPARATION_POLICY] != preparation_binding():
                raise ValueError('Frozen geometry preparation policy changed')
            self.backend = PreparationBackend(self.state)


def initialize_efficient(initializer, *args, **kwargs):
    paths = (HERE / 'efficient_defaults_v1.py', HERE / 'workflow_efficiency_v1.py',
        HERE / 'run_efficient_v1.py', HERE / 'ops/launch_efficient_v1.py',
        HERE / 'protocols/efficient_defaults_v1.md', HERE / 'protocols/workflow_efficiency_v1.md',
        HERE / 'geometry_preparation_v1.py', HERE / 'inspection_worker_v1.py',
        HERE / 'preparation_backend_v1.py', HERE / 'protocols/geometry_preparation_v1.md')
    frozen = {str(path): digest(path) for path in paths}
    preparation = preparation_binding()

    def initialize_base():
        directory = Path(initializer(*args, **kwargs))
        state = State(directory)
        if any(key in state.spec for key in (ENTRY_POLICY, POLICY, GEOMETRY_POLICY, PREPARATION_POLICY)):
            raise ValueError('Initialization-only: do not upgrade an existing policy-bound run')
        return directory

    directory = initialize_current(initialize_base)
    state = State(directory)
    state.spec.update({ENTRY_POLICY: dict(ENTRY_BINDING), POLICY: efficiency_binding(),
        PREPARATION_POLICY: preparation})
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    release['files'].update(frozen)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
