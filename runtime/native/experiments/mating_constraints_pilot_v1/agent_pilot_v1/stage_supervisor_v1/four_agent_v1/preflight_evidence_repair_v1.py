import copy
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np

from common import digest, object_hash, read, save
import acceptance_reuse_compute_v1 as reuse
import authored_acceptance_executor_v1 as executor


ORIGINAL_PREFLIGHT = reuse.preflight


def array_headers(path):
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in ('vertices.npy', 'faces.npy'):
            with archive.open(name) as stream:
                version = np.lib.format.read_magic(stream)
                shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
                result[name] = dict(shape=list(shape), dtype=str(dtype), fortran=fortran)
    return result


def compare_frames(frames):
    if len(frames) != 2 or not all(frame.get('completed') for frame in frames):
        return dict(available=False, reason='Two completed preflight measurements are required')
    first, second = [frame['measurements'].get('preflight', {}) for frame in frames]
    metrics = {}
    for key in sorted(first.keys() | second.keys()):
        if key not in first or key not in second:
            metrics[key] = dict(present_in_both=False, invariant=False)
            continue
        original, repeated = first[key], second[key]
        checks = dict(numeric_equal=bool(np.isclose(original['value'], repeated['value'], rtol=1e-7, atol=1e-8)),
            A_support_equal=original['A_faces'] == repeated['A_faces'],
            B_support_equal=original['B_faces'] == repeated['B_faces'],
            verdict_equal=original['passed'] == repeated['passed'])
        metrics[key] = dict(present_in_both=True, invariant=all(checks.values()), **checks,
            absolute_difference=abs(original['value'] - repeated['value']),
            failed_fields=[name for name, matched in checks.items() if not matched])
    return dict(available=True, metrics=metrics, numeric_tolerance=dict(rtol=1e-7, atol=1e-8),
        support_comparison='Exact ordered face ID lists, unchanged from original preflight',
        diagnostic_only=True)


def preflight(root, proposals, definition, code, directory, runner=executor.sandbox):
    directory = Path(directory)
    frames = []
    original_measure = executor.measure_batch
    original_random = executor.secrets.randbits

    def measure(source, contract, examples, workspace, runner=runner):
        frame = dict(label='proposed_pose_only', code_sha256=object_hash(source), completed=False)
        frames.append(frame)

        def seed(bits):
            value = original_random(bits)
            frame['blind_frame_seed'] = value
            generator = np.random.default_rng(value)
            rotation, unused = np.linalg.qr(generator.normal(size=(3, 3)))
            rotation[:, 0] *= np.linalg.det(rotation)
            frame['rotation'] = rotation.tolist()
            frame['translation_mm'] = (generator.normal(size=3) * 10).tolist()
            return value

        def capture(program, inputs, sandbox):
            frame['request'] = read(inputs / 'request.json')
            frame['input_sha256'] = {path.name: digest(path) for path in inputs.iterdir() if path.is_file()}
            frame['array_headers'] = {path.name: array_headers(path) for path in inputs.glob('*.npz')}
            try:
                return runner(program, inputs, sandbox)
            finally:
                record = sandbox / 'execution.json'
                if record.exists():
                    execution = read(record)
                    frame['execution'] = {key: execution.get(key) for key in ('status', 'returncode', 'stderr', 'seconds')}

        try:
            with patch.object(executor.secrets, 'randbits', seed):
                result = original_measure(source, contract, examples, workspace, runner=capture)
            frame.update(completed=True, measurements=copy.deepcopy(result))
            return result
        except Exception as error:
            frame.update(error_type=type(error).__name__, reason=str(error)[:1600])
            raise

    try:
        with patch.object(executor, 'measure_batch', measure):
            return ORIGINAL_PREFLIGHT(root, proposals, definition, code, directory, runner=runner)
    finally:
        report_path = directory / 'report.json'
        if report_path.exists():
            report = read(report_path)
            report.update(evidence_schema='preflight_runtime_evidence_v1', frames=frames,
                frame_comparison=compare_frames(frames),
                code_sha256=object_hash(code), definition_sha256=object_hash(definition),
                proposals=copy.deepcopy(proposals), root=str(root), thresholds_unchanged=True,
                counterexample_inputs_exposed=False, geometry_acceptance=False)
            save(report_path, report)
