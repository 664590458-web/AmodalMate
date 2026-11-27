import copy

from assembly_efficiency_v1 import Controller as AssemblyController, initialize_efficient_assembly
from common import HERE, digest, object_hash, read, save
from stage_workflow_v1 import State


POLICY = 'request_content_schema_v1'
FILES = ('request_content_schema_v1.py', 'run_assembly_efficiency_schema_v1.py',
         'ops/launch_assembly_efficiency_schema_v1.py')


def normalize_input_content(messages):
    result = copy.deepcopy(messages)
    for message in result:
        if message.get('role') not in ('system', 'developer', 'user'):
            continue
        content = message.get('content')
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    if not isinstance(item.get('text'), str):
                        raise ValueError('Input text content requires a string')
                    item['type'] = 'input_text'
    return result


def policy_binding():
    return dict(version=POLICY, change='input message text discriminator only',
                text_images_tools_and_geometry_unchanged=True)


class Controller(AssemblyController):
    def __init__(self, directory):
        super().__init__(directory)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Input-content schema correction must be explicitly frozen')

    def snapshot(self, role):
        return normalize_input_content(super().snapshot(role))


def bind(directory):
    state = State(directory)
    state.spec[POLICY] = policy_binding()
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory


def initialize_schema(initializer, *args, **kwargs):
    return bind(initialize_efficient_assembly(initializer, *args, **kwargs))
