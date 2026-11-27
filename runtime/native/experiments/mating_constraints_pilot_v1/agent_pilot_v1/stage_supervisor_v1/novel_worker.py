import argparse
from pathlib import Path
import shutil
import sys

from paths import AGENT, LIBRARY, ROOT, digest, load, read, save


def main(job):
    configuration=read(job)
    directory=Path(configuration['directory'])
    case=Path(configuration['root'])
    adaptive=AGENT/'adaptive_repair_v1'
    common=load('common',adaptive/'common.py')
    common.ROOT=ROOT
    sandbox=load('supervisor_numeric_sandbox',adaptive/'sandbox.py')
    sandbox.ROOT=adaptive
    execution=sandbox.execute((directory/'program.py').read_text(),case,directory/'sandbox')
    if execution['status']!='executed':
        raise ValueError('Novel script did not execute successfully')
    work=directory/'sandbox/work'
    if configuration.get('diagnostic_only'):
        result=work/'diagnosis.json'
        if result.is_symlink() or not result.is_file() or result.stat().st_size>16000:
            raise ValueError('Diagnosis must be a regular JSON file of at most 16000 bytes')
        findings=read(result)
        if not isinstance(findings,dict):
            raise ValueError('Diagnosis must be a JSON object')
        save(directory/'diagnosis.json',dict(findings=findings,independently_verified=False,
            stage_acceptance=False,method_applicability_override=False))
        return
    stage=configuration['stage']
    from checks import MESH_PATHS
    source=case/'outputs/mm/A_completed.png' if stage=='mm' else case/'outputs'/MESH_PATHS[stage]
    previous_hash=digest(source) if source.exists() else None
    if stage=='mm':
        import numpy as np
        from PIL import Image
        path=work/'A_completed.png'
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected A_completed.png, not a success claim')
        image=Image.open(path).convert('RGB')
        expected=Image.open(case/'inputs/A_visible_white.png')
        if image.size!=expected.size:
            raise ValueError('Image dimensions changed')
        destination=case/'outputs/mm';destination.mkdir(exist_ok=True)
        image.save(destination/'A_completed.png')
        pixels=np.asarray(image)
        Image.fromarray(np.dstack([pixels,(pixels.min(2)<245).astype(np.uint8)*255])).save(destination/'A_completed_rgba.png')
    else:
        validator=load('supervisor_npz_validator',adaptive/'validate.py')
        mesh=validator.checked_mesh(work/'repaired.npz')
        from checks import MESH_PATHS
        import numpy as np
        destination=case/'outputs'/MESH_PATHS[stage]
        destination.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(destination,vertices=mesh.vertices,faces=mesh.faces)
        if stage=='cleanup':
            proxy=mesh.convex_hull
            np.savez_compressed(destination.parent/'fit_proxy.npz',vertices=proxy.vertices,faces=proxy.faces)
    provenance=dict(kind='sandbox_post_edit_not_fresh_generation',stage=stage,
        source_sha256=previous_hash,output_sha256=digest(source),script_sha256=digest(directory/'program.py'),
        review_required=True,GT_used=False,B_used=False)
    save(case/'outputs'/('supervisor_'+stage+'_post_edit.json'),provenance,replace=True)
    if stage in ('mm','trellis'):
        tracking=case/'outputs/roi_tracking_v1'
        if tracking.exists():
            shutil.copytree(tracking,directory/'previous_roi_tracking')
            shutil.rmtree(tracking)
        import os
        os.environ['INTERFACE_CASE_ROOT']=str(case)
        load('common',LIBRARY/'common.py')
        tracker=load('supervisor_post_edit_roi',LIBRARY/'roi_tracking.py')
        tracker.record_mm_outputs()
        if stage=='trellis':
            tracker.record_trellis_input()
            tracker.bind_existing_generation()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    main(parser.parse_args().job)
