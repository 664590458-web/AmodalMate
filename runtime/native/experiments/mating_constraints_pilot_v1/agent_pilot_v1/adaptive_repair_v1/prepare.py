import argparse
import shutil

import numpy as np
from PIL import Image
import trimesh

from common import CASES, OLD, ROOT, STAGES, digest, geometry, guard, read, save


def proposals(root):
    result = []
    regional = root / 'outputs/local_interface/regional_evidence.json'
    if regional.exists():
        for record in read(regional).get('records', []):
            for rejected in record.get('rejections', []):
                candidate = rejected.get('candidate', {})
                if candidate.get('wall_count') == 1:
                    result.append(dict(origin_mm=candidate['origin_mm'], axis=candidate['axis'],
                        support_radius_proposed_mm=2 * candidate['fitted_radius_mm'],
                        observation_hypotheses=[record['start']], observation_error=1-record['source_visible_IoU'],
                        evidence=candidate['evidence'], kind='existing_bore_region'))
    result.extend(dict(row, kind='centerline_hypothesis') for row in read(root / 'outputs/agent_prepare_missing_result.json').get('rejections', []))
    unique = []
    for row in result:
        if any(np.linalg.norm(np.asarray(row['origin_mm'])-other['origin_mm']) < .05 * row['support_radius_proposed_mm'] for other in unique):
            continue
        if len(unique) == 4:
            break
        row.pop('reason', None)
        row['id'] = 'proposal_%02d' % len(unique)
        unique.append(row)
    return unique


def hits_and_normals(mesh, proposal, method):
    origin, axis = np.asarray(proposal['origin_mm']), np.asarray(proposal['axis'])
    frame = method.basis(axis)
    coordinates = (mesh.vertices-origin) @ frame
    projected = coordinates[mesh.faces, :2]
    lower, upper = projected.min(1), projected.max(1)
    radius = proposal['support_radius_proposed_mm']
    offsets = [[0., 0.], [.5*radius, 0.], [-.5*radius, 0.], [0., .5*radius], [0., -.5*radius]]
    rays = []
    for offset in offsets:
        selected = ((offset >= lower-1e-7) & (offset <= upper+1e-7)).all(1)
        hits = method.ray_hits(mesh.vertices, mesh.faces[selected], origin+frame[:, :2]@offset, axis)
        rays.append(dict(offset_mm=offset, hits_mm=np.round(hits, 8).tolist()))
    return rays


def main(case):
    guard()
    root = OLD / 'cases' / case
    output = ROOT / 'cases' / case / 'input'
    output.mkdir(parents=True, exist_ok=False)
    scale_path = root / 'outputs/scale_then_axis_v1/observation/scale_only.json'
    fit_path = root / 'outputs/scale_then_axis_v1/observation/fit.json'
    scale = read(scale_path)['scale_mm_per_model_unit']
    candidates = proposals(root)
    source_hashes = {}
    method = geometry()
    stages = {}
    for name, relative in STAGES.items():
        source = root / relative
        source_hashes[str(source)] = digest(source)
        shutil.copyfile(source, output / (name+'.npz'))
        mesh = method.load_mesh(source, scale)
        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        counts = np.bincount(labels)
        largest = np.argsort(-counts)[:8]
        stages[name] = dict(vertices=len(mesh.vertices), faces=len(mesh.faces), bounds_mm=mesh.bounds.tolist(),
            watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
            volume_mm3=float(mesh.volume), components=len(counts), largest_components=[])
        for index in largest:
            part = mesh.submesh([np.flatnonzero(labels == index)], append=True, repair=False)
            stages[name]['largest_components'].append(dict(faces=len(part.faces), watertight=bool(part.is_watertight),
                signed_volume_mm3=float(part.volume), bounds_mm=part.bounds.tolist()))
        stages[name]['proposal_rays'] = {row['id']: hits_and_normals(mesh, row, method) for row in candidates}
        if name == 'solid':
            for proposal in candidates:
                axial = (mesh.vertices - proposal['origin_mm']) @ np.asarray(proposal['axis'])
                proposal['allowed_segment_mm'] = [float(axial.min()-.01), float(axial.max()+.01)]
        print(case, name, len(mesh.faces), len(counts), flush=True)
    for relative, name in [
        ('inputs/A_occluded.png', 'A_occluded.png'), ('inputs/occluder_mask.png', 'mask.png'),
        ('outputs/mm/A_completed.png', 'MM.png'), ('inputs/camera.json', 'calibration.json'),
        ('outputs/scale_then_axis_v1/observation/fit.json', 'observation.json'),
        ('outputs/agent_review/stages.jpg', 'stages.jpg')]:
        source = root / relative
        shutil.copyfile(source, output / name)
        source_hashes[str(source)] = digest(source)
    source_hashes[str(scale_path)] = digest(scale_path)
    save(output / 'evidence.json', dict(case_id=case, stages=stages, proposals=candidates,
        source_to_mm=scale, pitch_mm=read(root/'outputs/solid_repair_final/repair.json')['pitch_mm'],
        GT_used=False, B_used=False, visible_protection='deferred_not_passed',
        contract='Output /work/repaired.npz in millimetres and /work/result.json with proposal_id, method_id, rationale. Or status=abstain. Only one proposal per execution. Never change origin/axis/scale.'))
    save(output.parent / 'input_freeze.json', dict(source_files=source_hashes,
        files={str(path): digest(path) for path in output.iterdir() if path.is_file()}, GT_used=False, B_used=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=CASES, required=True)
    main(parser.parse_args().case)
