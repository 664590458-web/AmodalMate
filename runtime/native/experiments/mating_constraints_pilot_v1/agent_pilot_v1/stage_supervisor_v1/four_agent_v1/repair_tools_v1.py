import copy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
from execution_reliability_v1 import LOCK
from body_repair_guidance_v1 import Controller as BodyController, initialize_body_review
import collaboration
import region_evidence_v1
from regions import validate_proposal as BASE_REGION_VALIDATE


POLICY = 'repair_tools_v1'
BASE_CONTRACT_HASH = collaboration.contract_hash
FILES = ('mm_local_geometry_v1.py', 'region_evidence_v1.py', 'repair_tools_v1.py', 'repair_tools_worker_v1.py',
    'run_repair_tools_v1.py', 'ops/launch_repair_tools_v1.py', 'ops/confirmed_repair_tools_v1.py',
    'ops/serial_repair_tools_v1.py', 'protocols/repair_tools_v1.md')
INSTRUCTIONS = '''Repair-tool clarification for NEW four-role v1 runs only. MM uses the original visible_geometry_v1 mechanism:
render the inferred geometry on a white canvas, then replace the original occluded region while preserving observed pixels.
This supports both removing excess generated material and completing missing material. Use the existing geometric proposal contract.
MM owns inference, script and whole-body review. A partial numerical pass does not approve main-body defects, hidden openings or GT fidelity.
Global retains actual-B review and authorized textual B guidance; MM still cannot read raw B or GT.
Assembly/global: separate current geometry evidence_ids from failure_refs. A rejected repair is useful as a counterexample,
not positive geometric evidence. Cite it using its current artifact hash and explain how the new plan avoids that failure.
No failed trial grants editing authorization, no stale diagnosis is automatically refreshed, and original global region/plan approval remains.
Reference errors name the exact offending ID and reason; correct the field or obtain new evidence, do not blindly repeat the proposal.'''


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash(INSTRUCTIONS),
        sources={name: digest(HERE / name) for name in FILES}, automatic_acceptance=False,
        manual_sample_geometry=False, legacy_schema_unchanged=True, mm_geometry_mode='legacy_occlusion_replacement')


class BackendMixin:
    def run_worker(self, root, settings, name='worker'):
        if settings.get('stage') != 'mm' or settings.get('operation') not in ('geometry_prior', 'reinspect'):
            return super().run_worker(root, settings, name)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen repair tools policy changed')
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if len(command) > 3 and Path(command[2]) == HERE / 'stage_worker.py':
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: policy_binding(), 'run_directory': str(self.state.directory),
                    'run_spec_sha256': digest(self.state.directory / 'spec.json')})
                save(job, payload)
                command[2] = str(HERE / 'repair_tools_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class RepairToolsMixin:
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Repair tools require explicitly initialized NEW v1 runs')
        super().__init__(directory)

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen repair tools policy changed')
        with self._reference_scope():
            messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        context = {'repair_tools_policy': POLICY}
        if role in ('assembly', 'global'):
            context['region_evidence_contract'] = region_evidence_v1.context(self.state)
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(context, ensure_ascii=False)))
        return messages

    @contextmanager
    def _reference_scope(self):
        import regions
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen repair tools policy changed')
        def validate(proposal, model_hash, evidence_ids):
            if proposal.get('model_hash') != model_hash:
                raise ValueError(json.dumps(dict(code='REGION_EVIDENCE_BINDING',
                    rejected=[dict(field='model_hash', reason='obsolete_mesh_or_scale')],
                    next_action='Re-measure current mesh/scale; do not reuse old approval.')))
            region_evidence_v1.validate(proposal, self.state, self.backend, evidence_ids)
            return BASE_REGION_VALIDATE(proposal, model_hash, evidence_ids)

        def contract(region):
            original = BASE_CONTRACT_HASH(region)
            return object_hash([original, region['failure_refs']]) if 'failure_refs' in region else original

        with LOCK, patch.object(regions, 'validate_proposal', validate), patch.object(collaboration, 'contract_hash', contract):
            yield

    def execute(self, role, action, args):
        with self._reference_scope():
            return super().execute(role, action, args)


class Controller(RepairToolsMixin, BodyController):
    pass


def initialize_repair_tools(initializer, *args, **kwargs):
    directory = Path(initialize_body_review(initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('attempts') or state.get('transactions') or state.get('status') != 'active' or POLICY in spec:
        raise ValueError('New runs only; never upgrade old experiments')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
