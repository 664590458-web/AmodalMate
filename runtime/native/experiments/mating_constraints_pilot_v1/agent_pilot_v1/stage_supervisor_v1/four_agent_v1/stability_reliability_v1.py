import copy
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
from execution_reliability_v1 import LOCK
from repair_tools_v1 import Controller as PreviousController, initialize_repair_tools
import deferred_validation_recovery_v1 as deferred
import stability_mm_colors_v1
import stability_preflight_v1
from stability_media_v1 import append_images


POLICY = 'stability_reliability_v1'
FILES = ('stability_reliability_v1.py', 'stability_media_v1.py', 'stability_mm_colors_v1.py',
    'gpu_solid_v1.py', 'gpu_solid_worker_v1.py', 'gpu_solid_core_v1.py',
    'stability_preflight_v1.py', 'stability_solid_v1.py', 'solid_compaction_v1.py', 'stability_worker_v1.py',
    'run_stability_reliability_v1.py', 'ops/launch_stability_reliability_v1.py',
    'ops/serial_stability_reliability_v1.py', 'ops/confirmed_stability_reliability_v1.py',
    'ops/stability_batch_fixed_v1.py',
    'protocols/stability_reliability_v1.md', 'deferred_validation_recovery_v1.py')
INSTRUCTIONS = '''Execution fixes for explicitly new four-role v1 runs, not new geometry policy:
MM uses original visible_geometry_v1 whole-occlusion replacement on a white canvas, not local overlay.
Observed colors outside top8 are supported only with >=20 original visible pixels and the SAME >=.95 color-fit checks.
No B/GT access is added. A rejected fit remains rejected; do not call this a guaranteed shape repair.
Rendered diagnostic /work images are resolved into hash-verified current-scope images for the authorized owner;
global may see current assembly diagnostics only when assembly B access is available. Historical-image labels remain explicit.
Do not rerender identical views just because a pathname was previously not attached. Viewing is not experimental progress.
Solid repair retains original 1024-grid parity voting, seam closure and final float64 extraction/export/boolean checks;
it removes only the unused intermediate extraction/simplification, not any final quality checks.
After valid solid extraction, a tolerance-bounded float64 compaction may remove redundant faces before candidate binding.
It must independently preserve material, topology, bounds and valid GLB export; otherwise the original solid is retained.
This does not fill holes, delete components, change scale, relax acceptance or bypass normal independent stage/role review.
Default voxel solidification uses the frozen gpu_parity_solid_v1 executor on the dedicated GPU, with original CPU
ray intersections and CUDA integer/bool grid processing. The former 512M dense-grid count is not its admission limit;
bounded device memory and the unchanged 24M active-cell extraction limit apply. No resolution reduction or UDF skin.
GPU capacity failures are computational, not geometry rejection. Preserve inputs and receipts; never regenerate to
work around GPU occupancy. Default execute_stage solid exposes this executor without any agent-authored geometry.
If mesh_workload.json reports unsafe extraction complexity, this is a COMPUTATIONAL CAPABILITY issue, not a geometric rejection.
TRELLIS should diagnose fragmentation/multilayers with MM and current mesh, then propose its own supported mesh repair,
using existing novel/known tools and review. Do not blindly decimate, lower voxel resolution, erase components or auto-accept.
Assembly preflight may reuse a successful program check ONLY for identical code, definition, geometry, pose, sources and run spec.
Full current selected/exported assembly checks, negative controls and role/global review still run; cache hits are not new progress.
When accepted assembly resolves earlier future/unknown repair checks, use the existing consult_role/return_advice route below,
not regeneration or approval bypass. Unresolved/failed/stale checks stay unresolved. No extra approval round is added.'''
DEFERRED_INSTRUCTIONS = deferred.INSTRUCTIONS.split('The newer acceptance-reuse optimization')[0].replace(
    'for this existing v1 run', 'for this explicitly enabled v1 run')


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', instructions_sha256=object_hash([INSTRUCTIONS, DEFERRED_INSTRUCTIONS]),
        sources={name: digest(HERE / name) for name in FILES}, automatic_acceptance=False,
        geometry_thresholds_changed=False, mm_geometry_mode='legacy_occlusion_replacement')


class BackendMixin:
    def execute(self, role, stage, *args, **kwargs):
        with LOCK, stability_preflight_v1.scope(self.state.directory):
            return super().execute(role, stage, *args, **kwargs)

    def run_worker(self, root, settings, name='worker'):
        if settings.get('stage') not in ('mm', 'solid', 'assembly'):
            return super().run_worker(root, settings, name)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen stability reliability policy changed')
        original_run = subprocess.run
        spec_sha256 = digest(self.state.directory / 'spec.json')

        def dispatch(command, *args, **kwargs):
            if (isinstance(command, (tuple, list)) and len(command) > 3
                    and Path(command[2]) in (HERE / 'stage_worker.py', HERE / 'reliability_worker_v1.py')):
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: policy_binding(), 'run_directory': str(self.state.directory),
                    'run_spec_sha256': digest(self.state.directory / 'spec.json'),
                    'stability_original_worker': Path(command[2]).name})
                save(job, payload)
                command[2] = str(HERE / 'stability_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            result = super().run_worker(root, settings, name)
        if (digest(self.state.directory / 'spec.json') != spec_sha256
                or self.state.spec.get(POLICY) != policy_binding()):
            raise ValueError('Frozen stability sources changed during execution')
        return result


class StabilityMixin:
    def __init__(self, directory):
        if read(Path(directory) / 'spec.json').get(POLICY) != policy_binding():
            raise ValueError('Stability fixes require explicitly initialized NEW v1 runs')
        super().__init__(directory)
        self.backend.__class__ = type('StabilityBackend', (BackendMixin, self.backend.__class__), {})

    def snapshot(self, role):
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen stability reliability sources changed')
        with LOCK, stability_mm_colors_v1.scope():
            messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        if role in ('trellis', 'global'):
            attempt = self.state.latest('solid')
            if attempt:
                report = self.backend.root(attempt) / 'mesh_workload.json'
                if report.is_file():
                    messages[1]['content'].append(dict(type='input_text', text=json.dumps(
                        dict(mesh_workload=read(report)), ensure_ascii=False)))
        if role in ('global', 'assembly'):
            try:
                evidence = deferred.current_evidence(self.state)
                if not evidence['unknown_checks']:
                    evidence = dict(available=False, reason='No deferred checks remain')
            except (ValueError, KeyError, FileNotFoundError) as error:
                evidence = dict(available=False, reason=str(error))
            messages[0]['content'] += '\n' + DEFERRED_INSTRUCTIONS
            messages[1]['content'].append(dict(type='input_text', text=json.dumps(
                dict(deferred_validation_recovery=evidence), ensure_ascii=False)))
        return append_images(messages, self.state, role)

    def execute(self, role, action, args):
        if 'deferred_validation' not in args:
            return super().execute(role, action, args)
        if role != 'assembly' or action != 'return_advice':
            raise PermissionError('Only consulted assembly return_advice can reconcile deferred validation')
        if set(args) - {'advice', 'evidence_ids', 'deferred_validation'} or not isinstance(args.get('advice'), str):
            raise ValueError('Use ordinary advice/evidence_ids plus deferred_validation')
        before = copy.deepcopy(self.state.data)
        try:
            resolution = deferred.resolve(self.state, args['deferred_validation'])
            forwarded = {key: value for key, value in args.items() if key != 'deferred_validation'}
            forwarded['advice'] += '\nReconciled into ' + resolution['version_id'] + '; normal global approval still required.'
            result = super().execute(role, action, forwarded)
        except Exception:
            self.state.data = before
            self.state.commit()
            raise
        return dict(result, deferred_validation=resolution)


class Controller(StabilityMixin, PreviousController):
    pass


def initialize_stability(initializer, *args, **kwargs):
    directory = Path(initialize_repair_tools(initializer, *args, **kwargs))
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if state.get('transactions') or state.get('attempts') or state.get('status') != 'active' or POLICY in spec:
        raise ValueError('New runs only; never silently upgrade frozen experiments')
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory
