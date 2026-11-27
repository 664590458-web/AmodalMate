import argparse
from pathlib import Path
import shutil

import numpy as np

from common import PROJECT, ROOT, digest, geometry, guard, read, save
from registry import promote
from sandbox import execute
from validate import checked_mesh


def check_control(code, inputs, directory, target, allow_abstain):
    execution = execute(code, inputs, directory)
    if execution['status'] != 'executed':
        return False
    result_path = directory/'work/result.json'
    if not result_path.is_file() or result_path.is_symlink():
        return False
    result = read(result_path)
    if result.get('status') == 'abstain':
        return allow_abstain and not (directory/'work/repaired.npz').exists()
    try:
        method = geometry()
        mesh = checked_mesh(directory/'work/repaired.npz')
        method.require_volume(mesh)
        expected, actual = method.solid(target), method.solid(mesh)
        return abs(float((expected-actual).volume()))+abs(float((actual-expected).volume())) <= 1e-6
    except (ValueError, OSError, RuntimeError):
        return False


def fixtures():
    import trimesh
    method = geometry()
    plate = trimesh.creation.box(extents=[10.,10.,2.])
    gap = method.cylinder([0.,0.,0.],[0.,0.,1.],1.,[-.4,.4])
    hollow = method.from_solid(method.solid(plate)-method.solid(gap))
    bore = method.from_solid(method.solid(plate)-method.solid(method.cylinder([0.,0.,0.],[0.,0.,1.],1.,[-2.,2.])))
    remote_gap = gap.copy(); remote_gap.apply_translation([3.5,0.,0.])
    remote = method.from_solid(method.solid(plate)-method.solid(remote_gap))
    yield 'positive_repair', plate, hollow, plate, None, False
    yield 'true_cavity_preserved', hollow, hollow, hollow, None, True
    yield 'valid_bore_preserved', bore, bore, bore, None, True
    yield 'outside_ROI_preserved', remote, remote, remote, None, True
    records = [
        ('old_003', 'case003_local_completion_v2/case_003/outputs/precision_export', 'A_regularized.glb'),
        ('old_004', 'case004_shell_followup_v1/case_004/outputs/interface_edit', 'mesh_mm.npz')]
    for name, relative, filename in records:
        directory = PROJECT/'experiments'/relative
        source = directory/filename
        if filename.endswith('.glb'):
            mesh = trimesh.load(source, force='mesh', process=False)
            mesh.apply_scale(1000)
        else:
            mesh = method.load_mesh(source)
        candidate = read(directory/'prediction.json')['candidate']
        yield name, mesh, mesh, mesh, candidate, True


def main(attempt):
    guard()
    output = attempt/'controls'
    output.mkdir(exist_ok=False)
    template = attempt.parents[1]/'input'
    code = (attempt/'program.py').read_text()
    results = {}
    for name, raw, before, target, candidate, allow_abstain in fixtures():
        inputs = output/name/'input'
        inputs.mkdir(parents=True)
        for filename in ('observation.json','calibration.json','mask.png','A_occluded.png','MM.png','stages.jpg'):
            shutil.copyfile(template/filename, inputs/filename)
        evidence = read(template/'evidence.json')
        proposal = dict(id='proposal_00',origin_mm=[0.,0.,0.],axis=[0.,0.,1.],support_radius_proposed_mm=2.,
                        allowed_segment_mm=[-1.1,1.1],observation_hypotheses=[0],observation_error=0.,kind='centerline_hypothesis')
        if candidate:
            proposal.update(origin_mm=candidate['origin_mm'],axis=candidate['axis'],
                            support_radius_proposed_mm=2*candidate['radius_mm'],allowed_segment_mm=candidate['wall_intervals_mm'][0])
        evidence.update(source_to_mm=1.,proposals=[proposal],stages={})
        for stage in ('decoded','native','standard','solid'):
            mesh = before if stage == 'solid' else raw
            np.savez_compressed(inputs/(stage+'.npz'),vertices=mesh.vertices,faces=mesh.faces)
            evidence['stages'][stage] = dict(vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),
                volume_mm3=float(mesh.volume),bounds_mm=mesh.bounds.tolist())
        save(inputs/'evidence.json',evidence)
        results[name] = check_control(code,inputs,output/name/'execution',target,allow_abstain)
    save(output/'report.json',dict(code_sha256=digest(attempt/'program.py'),results=results,
        artifacts={str(path):digest(path) for path in output.rglob('*') if path.is_file() and not path.is_symlink()}))
    promote(attempt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt',type=Path,required=True)
    args = parser.parse_args()
    if not args.attempt.resolve().is_relative_to(ROOT):
        raise ValueError('Independent paths only')
    main(args.attempt)
