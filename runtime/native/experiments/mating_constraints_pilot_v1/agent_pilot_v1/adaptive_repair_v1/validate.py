import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import trimesh

from common import PILOT, ROOT, digest, geometry, guard, load, read, save


def checked_mesh(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 512*1024**2:
        raise ValueError('Invalid mesh artifact')
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ['faces.npy', 'vertices.npy'] or sum(row.file_size for row in archive.infolist()) > 700*1024**2:
            raise ValueError('NPZ schema or expansion limit')
    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces = arrays['vertices'], arrays['faces']
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Invalid mesh array shape')
    if not np.isfinite(vertices).all() or vertices.dtype.kind != 'f' or faces.dtype.kind not in 'iu':
        raise ValueError('Invalid mesh values')
    if not 4 <= len(vertices) <= 6000000 or not 4 <= len(faces) <= 12000000 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Invalid mesh size/index')
    return trimesh.Trimesh(vertices, faces, process=False)


def roi_contains(proposal, evidence, inputs):
    fitting, calibration = read(inputs/'observation.json'), read(inputs/'calibration.json')
    mask = np.asarray(Image.open(inputs/'mask.png')) > 0
    poses = [row for row in fitting['candidates'] if row['start'] in proposal['observation_hypotheses']]
    for pose in poses:
        rotation = np.asarray(pose['observation_rotation_local_to_camera'])
        ends = np.asarray(proposal['origin_mm']) + np.asarray(proposal['allowed_segment_mm'])[:,None]*np.asarray(proposal['axis'])
        entry = ends[np.argmax(ends @ rotation[2])]
        positioned = (entry-np.asarray(fitting['raw_center_for_observation_only'])*evidence['source_to_mm']) @ rotation.T + np.r_[pose['observation_xy_mm'], 0.]
        pixels = np.floor([calibration['resolution']/2+positioned[0]*calibration['resolution']/calibration['span_mm'],
                           calibration['resolution']/2-positioned[1]*calibration['resolution']/calibration['span_mm']]).astype(int)
        if (pixels >= 0).all() and (pixels < np.array(mask.shape[::-1])).all() and mask[pixels[1],pixels[0]]:
            return True
    return False


def validate(inputs, attempt):
    record = dict(status='rejected', static_pass=False, GT_used=False, B_used=False,
                  visible_protection='deferred_not_passed', method_promoted=False)
    try:
        result_path = attempt/'work/result.json'
        if result_path.is_symlink() or result_path.stat().st_size > 32000:
            raise ValueError('Invalid result metadata')
        result = read(result_path)
        if result.get('status') == 'abstain':
            record.update(status='agent_abstained', reason=str(result.get('reason', 'unspecified'))[:2000])
            return record
        evidence = read(inputs/'evidence.json')
        proposal = next((row for row in evidence['proposals'] if row['id'] == result.get('proposal_id')), None)
        if proposal is None:
            raise ValueError('Output must select an immutable A-only proposal')
        geometry_method = geometry()
        mesh = checked_mesh(attempt/'work/repaired.npz')
        geometry_method.require_volume(mesh)
        source = geometry_method.load_mesh(inputs/'solid.npz', evidence['source_to_mm'])
        geometry_method.require_volume(source)
        if not roi_contains(proposal, evidence, inputs):
            raise ValueError('Entry mouth outside A target ROI')
        if not np.allclose(mesh.bounds, source.bounds, rtol=0, atol=1e-6):
            raise ValueError('Global bounds/scale changed')
        before, after = geometry_method.solid(source), geometry_method.solid(mesh)
        region = geometry_method.solid(geometry_method.cylinder(proposal['origin_mm'], proposal['axis'],
                        proposal['support_radius_proposed_mm'], proposal['allowed_segment_mm']))
        added, removed = after-before, before-after
        outside = abs(float((added-region).volume()))+abs(float((removed-region).volume()))
        record.update(added_mm3=abs(float(added.volume())), removed_mm3=abs(float(removed.volume())), outside_edit_mm3=outside)
        if outside > 1e-6:
            raise ValueError('Repair changed material outside frozen local cylinder')
        experiment = load('experiment', PILOT/'missing_bore_v1/scripts/experiment.py')
        helpers = load('adaptive_localize', PILOT/'missing_bore_v1/scripts/localize.py')
        support = helpers.exact_support(mesh, np.asarray(proposal['origin_mm']), np.asarray(proposal['axis']),
                                        proposal['support_radius_proposed_mm'], geometry_method)
        candidate = dict(proposal, **support, id=proposal['id'], mesh_source=str(attempt/'work/repaired.npz'),
                         source_to_mm=1., missing_bore_hypothesis=True, local_support_verified=True,
                         support_fraction=1., B_used_for_location=False, GT_used=False)
        record.update(status='local_support_passed_exploratory', candidate=candidate,
                      cavity_semantics='not_certified_by_static_checks', topology=geometry_method.topology(mesh))
    except (ValueError, RuntimeError, KeyError, OSError, zipfile.BadZipFile) as error:
        record['reason'] = str(error)[:2000]
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    if not args.attempt.resolve().is_relative_to(ROOT) or not args.inputs.resolve().is_relative_to(ROOT):
        raise ValueError('Independent experiment paths only')
    guard()
    result = validate(args.inputs, args.attempt)
    save(args.attempt/'validation.json', result)
    print(json.dumps(result, ensure_ascii=False))
