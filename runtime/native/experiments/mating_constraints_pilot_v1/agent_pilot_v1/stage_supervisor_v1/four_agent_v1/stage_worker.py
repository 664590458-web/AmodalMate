import argparse
import os
from pathlib import Path
import shutil
import sys

from common import PROJECT, SUP, digest, load, read, save
from cleanup_proxy_v1 import ensure as ensure_fit_proxy


def sandbox_run(root, directory, code):
    adaptive = SUP.parent / 'adaptive_repair_v1'
    saved_common = sys.modules['common']
    try:
        legacy_common = load('common', adaptive / 'common.py')
        legacy_common.ROOT = SUP
        sandbox = load('four_isolated_numeric_sandbox', adaptive / 'sandbox.py')
        sandbox.ROOT = adaptive
        result = sandbox.execute(code, root, directory)
    finally:
        sys.modules['common'] = saved_common
    result['B_mounted'] = (root / 'inputs/B_full.ply').is_file()
    save(directory / 'execution.json', result)
    if result['status'] != 'executed':
        raise ValueError('Sandbox failed: ' + result.get('stderr', '')[-1600:])
    return directory / 'work'


def main(settings):
    root, stage = Path(settings['root']), settings['stage']
    if settings['operation'] == 'geometry_prior':
        from parameter_contract import validate_parameters
        validate_parameters(stage, 'geometry_prior', settings.get('parameters') or {})
        if not settings.get('mm_geometry_prior_v1'):
            raise PermissionError('Geometry-prior execution requires an enabled v1 run')
    if stage == 'mm' and (settings['operation'] == 'geometry_prior'
            or settings.get('phase') == 'inspect' and (root / 'outputs/mm/geometry_prior/result.json').exists()):
        prior = (settings.get('parameters') or {}).get('prior')
        if settings.get('phase') == 'inspect':
            prior = read(root / 'outputs/mm/geometry_prior/result.json')['prior']
        if prior == 'agent_geometry_v1':
            if not settings.get('mm_geometry_reasoning_v1'):
                raise PermissionError('Agent-owned geometry requires an enabled v1 run')
            from mm_geometry_reasoning import execute, inspect
            if settings.get('phase') == 'inspect':
                from mm_geometry_prior import isolate
                isolate(root)
                save(root / 'inspection/receipt.json', inspect(root, settings.get('geometry_prior_source'), settings.get('code')))
            else:
                execute(root, settings.get('geometry_prior_source'), settings['code'], settings['sandbox'])
            return
        from mm_geometry_prior import execute, inspect, isolate
        from tools import affine_slot_prior
        isolate(root)
        if settings.get('phase') == 'inspect':
            receipt = inspect(root, settings.get('geometry_prior_source'))
            save(root / 'inspection/receipt.json', receipt)
        else:
            execute(root, settings.get('geometry_prior_source'))
            if settings.get('phase') != 'execute':
                save(root / 'inspection/receipt.json', inspect(root, settings.get('geometry_prior_source')))
        return
    if stage == 'mm' and settings['operation'] == 'default' and settings.get('phase') != 'inspect':
        from mm_prompting import require_prompt
        require_prompt(settings.get('parameters') or {})
    cache = root / 'cache'
    cache.mkdir(exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(cache)
    sys.path.insert(0, str(SUP))
    from checks import MESH_PATHS, inspect_stage
    if settings.get('operation') == 'calibration_proposal' and settings.get('phase') != 'inspect':
        from parameter_contract import validate_parameters
        validate_parameters(stage, settings['operation'], settings.get('parameters') or {})
        from scale_calibration_v1 import execute as execute_calibration
        execute_calibration(root, settings['parameters']['proposal'])
        if settings.get('phase') != 'execute':
            inspect_outputs(settings)
        return
    if settings.get('phase') == 'inspect':
        inspect_outputs(settings)
        return
    operation = settings['operation']
    if stage == 'scale' and operation == 'default':
        ensure_fit_proxy(root, settings.get('cleanup_proxy_gpu'))
    if operation == 'render_views':
        from workflow_visualization_v1 import render
        render(root, Path(settings['sandbox']), settings['parameters'])
        return
    if operation in ('known', 'known_diagnostic'):
        from geometry_ops import known
        entry = settings['method']
        if digest(entry['code_path']) != entry['source_code_sha256']:
            raise ValueError('Registered known method changed')
        result = known(root, entry, settings.get('parameters') or {}, stage)
        if operation == 'known_diagnostic':
            save(root / 'diagnosis.json', result)
            return
        save(root / 'worker_result.json', dict(completed=True, result=result))
    if operation == 'diagnose':
        work = sandbox_run(root, Path(settings['sandbox']), settings['code'])
        if settings.get('workflow_diagnostic_output_v1'):
            from workflow_diagnostics_v1 import collect
            collect(root, work)
            return
        result_path = work / 'diagnosis.json'
        if result_path.is_symlink() or result_path.stat().st_size > 16000:
            raise ValueError('Diagnosis must be regular JSON of at most 16000 bytes')
        result = read(result_path)
        if not isinstance(result, dict):
            raise ValueError('Diagnosis must be an object, not a status claim')
        save(root / 'diagnosis.json', result)
        return
    if operation == 'region':
        from adapters import load_A
        from regions import render_region
        mesh, scale = load_A(root)
        contract = settings['region'].get('repair_plan', {}).get('structure_contract')
        if contract is not None:
            from structure_guard import inspect_structure
            result = inspect_structure(mesh, mesh, contract)
            save(root / 'structure_preflight.json', result)
            if not result['passed']:
                failures = [(row['feature_index'], row['failure_codes']) for row in result['protected_features'] if not row['passed']]
                raise ValueError('Structure protection preflight failed: ' + str(failures))
        render_region(mesh, settings['region'], root / 'region.jpg')
        return
    if operation == 'inspect_b':
        from adapters import inspect_b
        from joint_interfaces import render_b
        result = inspect_b(root, settings['attachment_type'])
        result['media'] = [render_b(root, root / 'B_inspection')]
        result['view_note'] = 'Complete B in its own coordinate frame; not an assembled pose'
        save(root / 'B_diagnosis.json', result)
        return
    proposal = root / 'inputs/restore_repaired.npz' if operation == 'restore' else None
    if operation == 'novel':
        work = sandbox_run(root, Path(settings['sandbox']), settings['code'])
        if stage in ('candidates', 'assembly'):
            artifact = work / ('candidates.json' if stage == 'candidates' else 'poses.json')
            if artifact.is_symlink() or not artifact.is_file() or artifact.stat().st_size > 4_000_000:
                raise ValueError('Proposal must be a regular bounded JSON artifact')
            proposal = read(artifact)
        elif stage == 'repair':
            proposal = work / 'repaired.npz'
        elif stage == 'mm':
            from PIL import Image
            import numpy as np
            image = Image.open(work / 'A_completed.png').convert('RGB')
            visible = np.asarray(Image.open(root / 'inputs/A_visible_white.png').convert('RGB'))
            mask = np.asarray(Image.open(root / 'inputs/occluder_mask.png')) >= 128
            values = np.asarray(image)
            if values.shape != visible.shape or not np.array_equal(values[~mask], visible[~mask]):
                raise ValueError('MM visible pixels changed')
            destination = root / 'outputs/mm'
            destination.mkdir(exist_ok=True)
            image.save(destination / 'A_completed.png')
            Image.fromarray(np.dstack([values, (values.min(2) < 245).astype(np.uint8) * 255])).save(destination / 'A_completed_rgba.png')
        elif stage in MESH_PATHS:
            import numpy as np
            import trimesh
            arrays = np.load(work / 'repaired.npz', allow_pickle=False)
            vertices, faces = arrays['vertices'], arrays['faces']
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError('Invalid native vertices')
            if faces.dtype.kind not in 'iu' or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError('Invalid triangle indices')
            path = root / 'outputs' / MESH_PATHS[stage]
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, vertices=vertices, faces=faces)
        else:
            raise ValueError('No novel scale override; use registered A-only scale estimation')
    if stage in ('candidates', 'repair', 'assembly'):
        from adapters import assemble, repair
        if stage == 'candidates':
            from joint_interfaces import candidates
            result = candidates(root, settings['attachment_type'], proposal)
        elif stage == 'repair':
            result = repair(root, settings['attachment_type'], settings['region'],
                settings.get('repair_operation', 'identity'), proposal)
            if operation == 'restore':
                shutil.copy2(proposal, root / 'outputs/stage_repair/repaired.npz')
        else:
            result = assemble(root, settings['attachment_type'], proposal, settings.get('acceptance_profile'))
        save(root / 'worker_result.json', dict(completed=True, result=dict(stage=stage,
            passed=result.get('passed'), independent_validator=True)))
    elif operation not in ('import', 'novel', 'known'):
        if stage in ('mm', 'trellis') and settings.get('global_generation_seed') is not None:
            import random
            import numpy as np
            import torch
            seed = settings['global_generation_seed']
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        legacy = load('four_legacy_stage_worker', SUP / 'worker.py')
        if stage == 'mm' and settings.get('global_generation_seed') is not None:
            original_setup = legacy.setup

            def seeded_setup(workspace, allow_b):
                configured = original_setup(workspace, allow_b)
                import api_server_flux_inpainting as server
                original_loader = server._load_pipeline_if_needed

                def seeded_loader():
                    pipeline = original_loader()
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    return pipeline

                server._load_pipeline_if_needed = seeded_loader
                return configured

            legacy.setup = seeded_setup
        legacy.main(Path(settings['job']))
    else:
        save(root / 'worker_result.json', dict(completed=True, result=dict(imported=operation == 'import')))
    if stage == 'cleanup' and operation in ('default', 'novel', 'known', 'import'):
        ensure_fit_proxy(root, settings.get('cleanup_proxy_gpu'), newly_cleaned_default=operation == 'default')
    if settings.get('phase') != 'execute':
        inspect_outputs(settings)


def inspect_outputs(settings):
    root, stage = Path(settings['root']), settings['stage']
    sys.path.insert(0, str(SUP))
    from checks import inspect_stage
    output = root / 'inspection'
    candidate_path = root / 'outputs/agent_frozen/candidates.json'
    if stage == 'candidates' and (settings['operation'] not in ('import', 'reinspect')
            or (candidate_path.exists() and read(candidate_path).get('policy') == 'joint_AB_interface_selection_v1')):
        from joint_interfaces import inspect_candidates
        receipt = inspect_candidates(root, output, settings['attachment_type'])
    else:
        receipt = inspect_stage(root, stage, output, True)
    if stage == 'scale' and (settings.get('operation') == 'calibration_proposal'
            or (root / 'outputs/scale_then_axis_v1/observation/calibration_proposal.json').exists()):
        from scale_calibration_v1 import inspect as inspect_calibration
        try:
            verified = inspect_calibration(root, (settings.get('parameters') or {}).get('proposal'), output)
            receipt['checks'].update(verified['checks'])
            receipt['evidence']['calibration_verification'] = verified['evidence']
            receipt['media'].extend(verified['media'])
        except (ValueError, KeyError, OSError, TypeError) as error:
            receipt['checks']['calibration_verified'] = False
            receipt['evidence']['calibration_error'] = str(error)[:1800]
        receipt['hard_pass'] = all(receipt['checks'].values())
    if stage == 'repair' and settings.get('v1_collaboration'):
        from repair_comparison import inspect_repair
        comparison = inspect_repair(root, settings['region'], output)
        receipt['repair_comparison'] = comparison
        receipt['checks']['independent_repair_region'] = comparison['region_check']['passed']
        if settings.get('structure_protection_v1'):
            receipt['checks']['measured_structure_preservation'] = comparison.get('structure_guard', {}).get('passed') is True
        if settings['operation'] == 'restore':
            receipt['checks']['restored_native_bytes_unchanged'] = (
                digest(root / 'inputs/restore_repaired.npz') == digest(root / 'outputs/stage_repair/repaired.npz'))
        receipt['hard_pass'] = all(receipt['checks'].values())
        receipt['media'].insert(0, comparison['same_camera_comparison'])
    if settings.get('acceptance_profile'):
        from exploration import require_profile
        receipt['acceptance_profile'] = require_profile(settings['acceptance_profile'])['id']
        receipt['strict_geometry_success_not_implied'] = True
    if stage == 'assembly':
        evidence = receipt['evidence']
        records = evidence.pop('all_records', [])
        poses = evidence.pop('feasible_poses', [])
        evidence.update(tested_pose_count=len(records), feasible_pose_count=len(poses),
            minimum_overlap_mm3=min((row['full_B_overlap_mm3'] for row in records if row.get('full_B_overlap_mm3') is not None), default=None),
            results_path='outputs/stage_assembly/results.json')
    save(root / 'inspection/receipt.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    arguments = parser.parse_args()
    settings = read(arguments.job)
    settings['job'] = str(arguments.job)
    try:
        main(settings)
    except Exception as error:
        root = Path(settings['root'])
        save(root / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise
