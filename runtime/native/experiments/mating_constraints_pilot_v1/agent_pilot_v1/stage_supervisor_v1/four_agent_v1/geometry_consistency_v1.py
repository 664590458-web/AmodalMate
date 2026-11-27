from pathlib import Path

from common import HERE, digest, object_hash, read, save
from runtime import Controller as FrozenController
from state import State


POLICY = 'geometry_consistency_v1'
INSTRUCTIONS = '''Geometry consistency policy for all four v1 roles:
For mesh identity/no-op operations and preservation of unedited geometry, write: "Geometry remains consistent, with no substantive geometric change; normal floating-point calculation and export roundoff is allowed." 中文：几何保持一致，无实质改形，允许浮点计算和导出舍入误差，不要求顶点逐值或逐位完全相同。
Use this wording in plans, validation items, assessments, task cards and new experience records. Geometric "unchanged", "exact identity", "zero displacement" and "完全相同" mean preservation under the existing independent checks, not literal array or byte equality. This also governs geometric wording quoted from older methods in this new run.
Use current independent preservation/region measurements and the existing numerical allowances. If they support preservation and the only discrepancy is normal numerical roundoff, record it briefly as non-blocking and continue the existing review. Do not reject solely because array_equal/vertices_equal is false or measured displacement is not exactly zero. Do not require a new plan approval, a diagnostic solely to prove literal equality, or a copy/re-export retry solely to remove such roundoff. Global must not turn geometric preservation into a bitwise promise.
This is not automatic acceptance or a new tolerance: retain the normal review and every existing threshold. Real deformation, material removal/addition, scale or topology changes, collision and failed numeric checks remain subject to their original checks; "small" or "looks fine" alone does not establish roundoff. If existing evidence does not establish numerical noise, investigate the actual discrepancy without assuming preservation.
File provenance, immutable source artifacts, SHA256 hashes, approved code/parameters, B/GT permissions and protected image pixels still require their original exact checks. Geometric consistency does not authorize changing those files or bypassing an approval. Keep audit-byte identity separate from mesh geometry fidelity.'''


def policy_binding():
    return dict(version=POLICY, instructions_sha256=object_hash(INSTRUCTIONS))


class Controller(FrozenController):
    def snapshot(self, role):
        binding = self.state.spec.get(POLICY)
        if binding is not None and binding != policy_binding():
            raise ValueError('Frozen geometry consistency policy changed')
        messages = super().snapshot(role)
        if binding is not None:
            messages[0] = dict(messages[0], content=messages[0]['content'] + '\n' + INSTRUCTIONS)
        return messages


def initialize_current(initializer, *args, **kwargs):
    directory = Path(initializer(*args, **kwargs))
    state = State(directory)
    if state.data['status'] != 'active' or any(state.data[key] for key in
            ('attempts', 'transactions', 'diagnostics', 'events', 'retrievals', 'task_cards')) or POLICY in state.spec:
        raise ValueError('Geometry consistency policy is initialization-only; do not upgrade an existing run')
    state.spec[POLICY] = policy_binding()
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for path in (Path(__file__).resolve(), HERE / 'run_current.py', HERE / 'ops/launch_current.py',
            HERE / 'protocols/geometry_consistency_v1.md'):
        release['files'][str(path)] = digest(path)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
