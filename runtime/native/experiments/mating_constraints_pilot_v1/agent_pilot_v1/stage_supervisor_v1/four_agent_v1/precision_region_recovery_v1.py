import base64
import copy
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import trimesh

from common import CPU, HERE, STAGES, copy_tree, digest, object_hash, read, save, verify
from ops.assemble_18181_seed43_v1 import ImportedBackend, TrialController


POLICY = 'precision_region_recovery_v1'
INSTRUCTIONS = '''Explicit run-local recovery, still four-role v1. The previous rejected repair and its receipt remain historical failures. A new execute_stage with stage=repair, operation=reinspect and a normal evidence-based rework plan is now available only for the exact preserved approved repair. It changes no geometry, region or collision threshold. Independent inspection compares both the full-precision baseline and its deterministic float32 millimetre representation against the unchanged output. Only if that representation is within the existing length tolerance AND the original region-volume test passes in that representation can the outside difference be classified as numerical roundoff. The raw failed measurement remains visible. This is not shape or assembly approval. Review the new receipt and the supplied preserved cross-section, then continue normal fresh assembly, authored acceptance and global review. Do not regenerate, expand a region merely to hide roundoff, or re-export solely to eliminate it. Genuine collision/shape defects still require agent-owned diagnosis and repair. The old assembly failed and is not evidence of current repaired fit. Diagnostic images are historical evidence bound to the identical repair, not new experiments.'''


def precision_check(original, modified, proposal, model_hash, length_tolerance_mm, checker=None):
    from regions import change_check
    checker = checker or change_check
    raw = checker(original, modified, proposal, model_hash)
    result = copy.deepcopy(raw)
    if raw['passed']:
        result['precision_reconciliation'] = dict(applied=False, raw_region_check=raw)
        return result
    tolerance = float(length_tolerance_mm)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Existing positive length tolerance required')
    vertices = np.asarray(original.vertices, dtype=np.float64)
    rounded = vertices.astype(np.float32).astype(np.float64)
    displacement = float(np.linalg.norm(rounded - vertices, axis=1).max())
    proof = dict(applied=False, representation='float32_A_native_mm',
        raw_region_check=raw, baseline_rounding_max_mm=displacement,
        existing_length_tolerance_mm=tolerance, collision_checks_changed=False,
        region_volume_threshold_changed=False, geometry_changed=False)
    result['precision_reconciliation'] = proof
    if not np.isfinite(rounded).all() or displacement > tolerance:
        proof['reason'] = 'Baseline quantization exceeds the existing length allowance'
        return result
    quantized = trimesh.Trimesh(rounded, np.asarray(original.faces), process=False)
    normalized = checker(quantized, modified, proposal, model_hash)
    proof['same_precision_region_check'] = normalized
    proof['applied'] = normalized['passed'] is True
    result['passed'] = normalized['passed'] is True
    result['next_action'] = 'review_repair' if result['passed'] else raw['next_action']
    result['decision_basis'] = 'raw_region_check' if not result['passed'] else 'independent_same_precision_region_check'
    return result


def overlay_path(directory):
    directory = Path(directory)
    return HERE / 'reports' / directory.name / POLICY / 'overlay.json'


def verified_overlay(directory):
    directory = Path(directory).resolve()
    record = read(overlay_path(directory))
    if record['run'] != str(directory) or not record.get('user_authorization'):
        raise PermissionError('Explicit run-local continuation required')
    if digest(directory / 'spec.json') != record['spec_sha256'] or digest(directory / 'release.json') != record['release_sha256']:
        raise ValueError('Frozen spec/release changed')
    for filename, checksum in record['overlay_sources'].items():
        if digest(filename) != checksum:
            raise ValueError('Recovery source changed: ' + filename)
    return record


def repair_binding(backend):
    import collaboration
    state = backend.state
    previous = state.latest('repair')
    if not previous or previous['status'] != 'rejected' or previous.get('operation') != 'novel':
        raise ValueError('Only a preserved rejected agent-authored repair is eligible')
    checks = previous['receipt']['checks']
    if checks != dict(worker_completed=True, validated_repair=False, independent_repair_region=False):
        raise ValueError('Recovery must not mask other failed checks')
    if previous['dependencies'] != {key: state.data['current'][key] for key in STAGES[:STAGES.index('repair')]}:
        raise ValueError('Repair upstream dependencies changed')
    region = next(row for row in state.data['regions'] if row['region_id'] == previous['region_id'])
    plan = collaboration.validate_plan(state, region)
    if region['status'] != 'approved' or plan['plan_id'] != previous['repair_plan_id']:
        raise ValueError('The same globally approved repair contract is required')
    if region['model_hash'] != backend.model_hash():
        raise ValueError('Repair source model changed')
    if state.spec.get('structure_protection_v1'):
        raise ValueError('This recovery must not override measured structure-protection contracts')
    source = backend.root(previous)
    verify(source, previous['files'])
    return dict(source_attempt=copy.deepcopy(previous), source_root=str(source),
        region=copy.deepcopy(region), region_sha256=object_hash(region),
        length_tolerance_mm=state.spec['numerical']['length_tolerance_mm'])


def preserved_media(state, record, role):
    from interface_access import b_available
    if role != 'assembly' or not b_available(state, role):
        return []
    repair = state.latest('repair')
    if not repair:
        return []
    expected = record['source_attempt']['files']['outputs/stage_repair/repaired.npz']
    if repair.get('files', {}).get('outputs/stage_repair/repaired.npz') != expected:
        return []
    paths = []
    for identity in record.get('diagnostic_ids', []):
        diagnostic = next(row for row in state.data['diagnostics'] if row['id'] == identity)
        if diagnostic['owner'] != role or diagnostic['status'] != 'completed':
            continue
        for name in diagnostic.get('findings', {}).get('media', []):
            relative = Path(name)
            if relative.is_absolute():
                if not relative.is_relative_to('/work'):
                    continue
                relative = Path('work') / relative.relative_to('/work')
            if relative.parts[:1] != ('work',) or '..' in relative.parts or relative.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                continue
            directory = state.directory / 'diagnostics' / identity / 'sandbox'
            path = directory / relative
            if (not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink()
                    or not path.is_file() or diagnostic.get('artifact_files', {}).get(str(relative)) != digest(path)):
                raise ValueError('Unverified diagnostic image')
            paths.append(path)
    return paths[:2]


class Backend(ImportedBackend):
    def reinspection_option(self, stage):
        if stage != 'repair':
            return super().reinspection_option(stage)
        record = verified_overlay(self.run)
        previous = self.state.latest('repair')
        if previous is None or previous['id'] != record['source_attempt']['id'] or previous['status'] != 'rejected':
            return dict(available=False)
        bound = repair_binding(self)
        if bound != {key: record[key] for key in bound}:
            raise ValueError('Repair recovery evidence changed')
        return dict(available=True, previous_attempt=previous['id'], source_attempt=previous['id'],
            operation='reinspect', geometry_changed=False, automatic_acceptance=False,
            reason='Authorized independent float32 representation reconciliation; original failures retained')

    def run_worker(self, root, settings, name='worker'):
        if name != 'worker' or settings['stage'] != 'repair' or settings['operation'] != 'reinspect':
            return super().run_worker(root, settings, name)
        record = verified_overlay(self.run)
        if settings['region'] != record['region']:
            raise ValueError('Approved region changed')
        directory = root.parent.parent.parent
        job = directory / 'inspection_job.json'
        save(job, dict(root=str(root), run=str(self.run), overlay=str(overlay_path(self.run))))
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        with (directory / 'worker.log').open('x') as stream:
            return subprocess.run([CPU, '-B', str(HERE / 'precision_region_worker_v1.py'), '--job', str(job)],
                env=environment, stdout=stream, stderr=subprocess.STDOUT).returncode


class Controller(TrialController):
    def __init__(self, directory):
        self.recovery = verified_overlay(directory)
        super().__init__(directory)
        self.backend = Backend(self.state)

    def snapshot(self, role):
        from PIL import Image
        messages = copy.deepcopy(super().snapshot(role))
        if role not in ('global', 'assembly'):
            return messages
        messages[0]['content'] += '\n' + INSTRUCTIONS
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(dict(
            precision_recovery=self.backend.reinspection_option('repair'),
            historical_repair=self.recovery['source_attempt']['id'], new_geometry_or_pose_supplied=False))))
        for path in preserved_media(self.state, self.recovery, role):
            with Image.open(path) as original:
                image = original.convert('RGB')
                image.thumbnail((1000, 700))
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=85)
            messages[1]['content'].append(dict(type='input_text', text='Preserved repair diagnostic image, not new geometry: ' + path.name))
            messages[1]['content'].append(dict(type='input_image', image_url='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()))
        return messages
