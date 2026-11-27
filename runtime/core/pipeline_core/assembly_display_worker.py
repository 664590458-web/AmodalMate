import argparse
from pathlib import Path
import sys


def inputs(root):
    import numpy as np
    import trimesh
    from adapters import load_A
    from .storage import read, digest
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    for key, name in [('A_sha256', 'outputs/solid_repair_final/raw.npz'), ('B_sha256', 'inputs/B_full.ply')]:
        if frozen.get(key) != digest(root / name):
            raise ValueError('Frozen candidate source changed: ' + key)
    moving, scale = load_A(root, repaired=True)
    fixed = trimesh.load(root / 'inputs/B_full.ply', force='mesh', process=False)
    for mesh in (moving, fixed):
        if (not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0
                or mesh.faces.max() >= len(mesh.vertices) or not mesh.is_volume):
            raise ValueError('Assembly requires usable finite closed input meshes')
    return frozen, moving, fixed


def pose_transform(pose, frozen):
    import numpy as np
    from adapters import validate_pose
    if (not isinstance(pose, dict) or set(pose) != {'candidate_id', 'A_to_B_R', 'A_to_B_t_mm'}
            or pose['candidate_id'] not in {row['id'] for row in frozen['candidates']}):
        raise ValueError('Pose must reference a current candidate without extra pass fields')
    rotation, translation = validate_pose(pose['A_to_B_R'], pose['A_to_B_t_mm'])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation * .001, translation * .001
    return transform


def assemble(root, proposals):
    import numpy as np
    import trimesh
    from .storage import save, digest
    from .assembly_display import MODEL, POLICY
    if not isinstance(proposals, list) or len(proposals) != 1:
        raise ValueError('Submit one evidence-supported pose per visual trial; no numeric exhaustive search')
    frozen, moving, fixed = inputs(root)
    pose = proposals[0]
    transform = pose_transform(pose, frozen)
    scene = trimesh.Scene()
    for name, mesh, matrix, color in [('A', moving, transform, [85, 155, 225, 255]),
            ('B', fixed, np.diag([.001, .001, .001, 1.]), [245, 155, 45, 255])]:
        mesh.visual.face_colors = color
        scene.add_geometry(mesh, geom_name=name, node_name=name, transform=matrix)
    output = root / MODEL
    output.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output)
    result = dict(passed=None, technical_admission_pending=True, visual_review_pending=True,
        selected=pose, candidates=[dict(id=pose['candidate_id'], assembly=str(output))],
        B_modified=False, GT_used=False, acceptance_level='visual_review_pending',
        acceptance_scope=POLICY, precision_certified=False, model_sha256=digest(output))
    save(output.parent / 'results.json', result)
    return result


def inspect(root):
    import numpy as np
    import trimesh
    from .assembly_display import MODEL, IMAGES, binding
    from .storage import read, save, digest
    frozen, moving, fixed = inputs(root)
    result = read(root / 'outputs/stage_assembly/results.json')
    model = root / MODEL
    if model.is_symlink() or digest(model) != result['model_sha256']:
        raise ValueError('Assembly export missing or changed')
    scene = trimesh.load(model, force='scene', process=False)
    if set(scene.graph.nodes_geometry) != {'A', 'B'} or set(scene.geometry) != {'A', 'B'}:
        raise ValueError('Export must contain exactly A and B')
    transform = pose_transform(result['selected'], frozen)
    parts = []
    for name, original, expected in [('A', moving, transform), ('B', fixed, np.diag([.001, .001, .001, 1.]))]:
        matrix, geometry = scene.graph[name]
        exported = scene.geometry[geometry]
        if (geometry != name or not np.array_equal(exported.faces, original.faces)
                or not np.array_equal(exported.vertices, np.asarray(original.vertices, dtype=np.float32))
                or not np.array_equal(matrix, expected)):
            raise ValueError('Export changed source topology, representable coordinates or rigid pose: ' + name)
        part = exported.copy()
        part.apply_transform(matrix)
        part.apply_scale(1000.)
        if not np.isfinite(part.vertices).all():
            raise ValueError('Invalid exported scene coordinates')
        parts.append(part)
    destination = root / 'inspection'
    destination.mkdir(parents=True, exist_ok=True)
    render_views(parts, destination)
    worker = read(root / 'worker_result.json')
    checks = dict(worker_completed=worker.get('completed') is True, usable_meshes=True,
        current_candidate=True, finite_rigid_pose=True, B_unchanged=True,
        export_integrity=True, current_multiview_and_interface_images=True)
    result.update(technical_admission_pending=False, technical_admission_passed=all(checks.values()))
    save(root / 'outputs/stage_assembly/results.json', result)
    receipt = dict(hard_pass=all(checks.values()), checks=checks, evidence=result,
        display_policy=binding(), media=[str(root / name) for name in IMAGES],
        generated_output_is_not_review_acceptance=True, GT_used=False)
    save(destination / 'receipt.json', receipt)
    return receipt


def render_views(parts, destination):
    import numpy as np
    from PIL import Image, ImageDraw
    from paths import LIBRARY, load
    geometry = load('assembly_display_renderer', LIBRARY / 'geometry.py')
    colors = [(85, 155, 225), (245, 155, 45)]
    directions = ((1., 1.4, 1.2), (-1., 1.4, -1.2), (1., -1.3, 1.2))
    for filename, framing in [('assembly_views.jpg', parts), ('interface_views.jpg', [parts[1]])]:
        sheet = Image.new('RGB', (1536, 544), 'white')
        for index, eye in enumerate(directions):
            normal = geometry.unit(eye)
            right = geometry.unit(np.cross([0., 1., 0.], normal))
            frame = np.column_stack([right, np.cross(normal, right), normal])
            coordinates = np.vstack([mesh.vertices for mesh in framing]) @ frame
            center = ((coordinates.min(0) + coordinates.max(0)) / 2) @ frame.T
            view = dict(frame=frame.tolist(), center_mm=center.tolist(),
                span_mm=float(np.ptp(coordinates, axis=0)[:2].max() * 1.4), resolution=512)
            output = np.full((512, 512, 3), 255, dtype=np.uint8)
            depth = np.full((512, 512), -np.inf)
            for mesh, color in zip(parts, colors):
                rgb, identifiers, current_depth = geometry.render(mesh.vertices, mesh.faces, view, color=color)
                visible = (identifiers >= 0) & (current_depth > depth)
                output[visible], depth[visible] = rgb[visible], current_depth[visible]
            sheet.paste(Image.fromarray(output), (512 * index, 32))
            ImageDraw.Draw(sheet).text((512 * index + 8, 8),
                'A blue / B orange | ' + ('B-focused' if len(framing) == 1 else 'overall'), fill='black')
        sheet.save(destination / filename, quality=95)


def run(settings):
    from .storage import read, save, digest
    from common import manifest, verify
    from stage_worker import sandbox_run
    root = Path(settings['root'])
    if settings.get('stage') != 'assembly' or settings.get('phase') not in ('execute', 'inspect'):
        raise ValueError('Display worker only accepts assembly execution/inspection')
    protected = {name: value for name, value in manifest(root).items()
        if name.startswith(('inputs/', 'trials/')) or name.startswith('outputs/')
        and not name.startswith('outputs/stage_assembly/')}
    source = settings.get('original_geometry_source')
    if source:
        from original_assembly_v1 import verify_source
        verify_source(root, source)
    try:
        if settings['phase'] == 'execute':
            if settings['operation'] != 'novel' or not isinstance(settings.get('code'), str):
                raise ValueError('Display assembly uses an explicit novel pose program, not numerical acceptance registration')
            work = sandbox_run(root, Path(settings['sandbox']), settings['code'])
            proposal = work / 'poses.json'
            if proposal.is_symlink() or not proposal.is_file() or proposal.stat().st_size > 4_000_000:
                raise ValueError('Regular bounded poses.json required')
            result = assemble(root, read(proposal))
            save(root / 'worker_result.json', dict(completed=True, result=dict(stage='assembly',
                passed=None, visual_review_pending=True, model_sha256=result['model_sha256'])))
        else:
            inspect(root)
    finally:
        verify(root, protected)
        if source:
            verify_source(root, source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--job-sha256', required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    sys.path[:] = [str(package.parent), str(args.source_root), str(args.source_root / 'ops'),
        str(args.source_root.parents[1]),
        *(entry for entry in sys.path if Path(entry or '.').resolve() != package)]
    from stability_runtime_bootstrap_v1 import bootstrap
    bootstrap()
    from pipeline_core.binding import verify_runtime_binding
    from pipeline_core.assembly_display import enabled
    from pipeline_core.storage import read, digest, save
    from pipeline_core.numeric_sandbox import scope
    import workflow_policy_v1
    import active_time_v1
    verify_runtime_binding(args.run, args.source_root)
    workflow_policy_v1.verify(args.run)
    spec = read(args.run / 'spec.json')
    if not enabled(spec) or args.job.is_symlink() or args.job != args.job.resolve() or not args.job.is_relative_to(args.run / 'attempts') or digest(args.job) != args.job_sha256:
        raise ValueError('Unbound or changed display worker job')
    settings = read(args.job)
    expected = args.job.parent / 'workspace/cases' / spec['case_id']
    if Path(settings['root']) != expected or expected != expected.resolve():
        raise PermissionError('Display worker must stay inside its current attempt')
    try:
        from pipeline_core.assembly_display_worker import run as execute
        with active_time_v1.scope(), scope(spec):
            execute(settings)
    except Exception as error:
        save(expected / 'failure.json', dict(error_type=type(error).__name__, category='worker_execution',
            reason=str(error)[:2400], geometry_verdict='not_established'))
        raise


if __name__ == '__main__':
    main()
