import copy
import os
import subprocess

from common import CPU, HERE, STAGES, digest, object_hash, read, save, verify
from ops.assemble_18181_seed43_v1 import TrialController
from precision_region_recovery_v1 import Backend as PreviousBackend, Controller as PreviousController
from precision_region_recovery_v1 import verified_overlay as previous_overlay


POLICY = 'precision_roundtrip_recovery_v1'


def verified_overlay(directory):
    record = read(HERE / 'reports' / directory.name / POLICY / 'overlay.json')
    previous_overlay(directory)
    if record['run'] != str(directory.resolve()) or not record.get('user_authorization'):
        raise PermissionError('Explicit run-local continuation required')
    if digest(directory / 'spec.json') != record['spec_sha256'] or digest(directory / 'release.json') != record['release_sha256']:
        raise ValueError('Frozen configuration changed')
    for filename, checksum in record['overlay_sources'].items():
        if digest(filename) != checksum:
            raise ValueError('Recovery source changed: ' + filename)
    return record


def repair_binding(backend):
    import collaboration
    previous = previous_overlay(backend.run)
    state = backend.state
    attempt = state.latest('repair')
    if (attempt is None or attempt['status'] != 'rejected' or attempt['operation'] != 'reinspect'
            or attempt.get('inspection_source_attempt') != previous['source_attempt']['id']
            or not attempt.get('receipt', {}).get('precision_inspection')):
        raise ValueError('Only the previous precision reinspection can receive roundtrip review')
    if attempt['receipt']['checks'] != dict(worker_completed=True, validated_repair=False,
            independent_repair_region=False, finite_oriented_closed_volume=True):
        raise ValueError('Recovery must not mask other failed checks')
    if attempt['dependencies'] != {key: state.data['current'][key] for key in STAGES[:STAGES.index('repair')]}:
        raise ValueError('Current upstream changed')
    region = next(row for row in state.data['regions'] if row['region_id'] == attempt['region_id'])
    plan = collaboration.validate_plan(state, region)
    if (region != previous['region'] or plan['plan_id'] != attempt['repair_plan_id']
            or region['model_hash'] != backend.model_hash()):
        raise ValueError('Approved contract/model changed')
    source = backend.root(attempt)
    verify(source, attempt['files'])
    if attempt['files']['outputs/stage_repair/repaired.npz'] != previous['source_attempt']['files']['outputs/stage_repair/repaired.npz']:
        raise ValueError('Repair geometry changed')
    return dict(source_attempt=copy.deepcopy(attempt), source_root=str(source), region=copy.deepcopy(region),
        region_sha256=object_hash(region), length_tolerance_mm=state.spec['numerical']['length_tolerance_mm'])


class Backend(PreviousBackend):
    def reinspection_option(self, stage):
        if stage != 'repair':
            return super().reinspection_option(stage)
        record = verified_overlay(self.run)
        previous = self.state.latest('repair')
        if previous is None or previous['id'] != record['source_attempt']['id'] or previous['status'] != 'rejected':
            return dict(available=False)
        bound = repair_binding(self)
        if bound != {key: record[key] for key in bound}:
            raise ValueError('Recovery evidence changed')
        return dict(available=True, previous_attempt=previous['id'], source_attempt=previous['id'], operation='reinspect',
            geometry_changed=False, automatic_acceptance=False,
            reason='Independent verification of double-precision unit roundtrip on float32-origin geometry; thresholds unchanged')

    def run_worker(self, root, settings, name='worker'):
        if name != 'worker' or settings['stage'] != 'repair' or settings['operation'] != 'reinspect':
            return super().run_worker(root, settings, name)
        record = verified_overlay(self.run)
        if settings['region'] != record['region']:
            raise ValueError('Approved region changed')
        directory = root.parent.parent.parent
        job = directory / 'inspection_job.json'
        save(job, dict(root=str(root), run=str(self.run)))
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        with (directory / 'worker.log').open('x') as stream:
            return subprocess.run([CPU, '-B', str(HERE / 'precision_roundtrip_worker_v1.py'), '--job', str(job)],
                env=environment, stdout=stream, stderr=subprocess.STDOUT).returncode


class Controller(PreviousController):
    def __init__(self, directory):
        self.recovery = verified_overlay(directory)
        TrialController.__init__(self, directory)
        self.backend = Backend(self.state)

    def snapshot(self, role):
        messages = super().snapshot(role)
        if role in ('assembly', 'global'):
            messages[0]['content'] += ('\nThe first precision reconciliation still failed and remains preserved. '
                'A second read-only reinspection additionally checks EVERY candidate coordinate is a float32-origin value '
                'with no more than eight float64 epsilons of unit-roundtrip noise. Only then may the independent checker '
                'compare the exact float32 representations of both sides under the original region threshold. '
                'This is not arbitrary snapping, not new geometry and not permission to ignore collision. '
                'Review this new receipt and the supplied historical section, then continue actual assembly if supported.')
        return messages
