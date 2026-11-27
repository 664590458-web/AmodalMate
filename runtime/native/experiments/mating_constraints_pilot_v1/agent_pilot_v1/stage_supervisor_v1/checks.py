from pathlib import Path
import sys

from paths import LIBRARY, PROJECT, digest, load, read, save

MESH_PATHS={'trellis':'G4/raw.npz','cleanup':'official_geometry_standard/G4/raw.npz',
            'solid':'solid_repair_final/raw.npz'}


def mesh_evidence(path,root,destination,native_frame=True):
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.spatial.transform import Rotation
    if path.suffix=='.npz':
        arrays=np.load(path,allow_pickle=False)
        vertices,faces=arrays['vertices'],arrays['faces']
    else:
        loaded=trimesh.load(path,force='mesh',process=False)
        vertices,faces=loaded.vertices,loaded.faces
    if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or not np.isfinite(vertices).all():
        raise ValueError('Invalid mesh arrays')
    if not len(faces) or faces.dtype.kind not in 'iu' or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError('Invalid triangle indices')
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    labels=trimesh.graph.connected_component_labels(mesh.face_adjacency,node_count=len(faces))
    counts=np.bincount(labels)
    evidence=dict(vertices=len(vertices),faces=len(faces),bounds=mesh.bounds.tolist(),
        components=len(counts),largest_component_face_counts=sorted(counts.tolist(),reverse=True)[:8],
        watertight=bool(mesh.is_watertight),winding_consistent=bool(mesh.is_winding_consistent),
        is_volume=bool(mesh.is_volume),zero_area_faces=int((mesh.area_faces==0).sum()),
        coordinate_units='native unless source artifact explicitly declares mm')
    renderer=load('stage_preview_renderer',LIBRARY/'geometry.py')
    raw=root/'outputs/G4/raw.npz'
    original=np.load(raw,allow_pickle=False)['vertices'] if native_frame and raw.exists() else vertices
    center=(original.min(0)+original.max(0))/2
    span=float(np.linalg.norm(np.ptp(original,axis=0))*1.15)
    if span<=0:
        raise ValueError('Degenerate mesh extent')
    sheet=Image.new('RGB',(1152,384),'white')
    for index,angles in enumerate(([0,0,0],[0,90,0],[25,35,0])):
        frame=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
        camera=dict(frame=frame.tolist(),center_mm=center.tolist(),span_mm=span,resolution=384)
        rendered=renderer.render(vertices,faces,camera)[0]
        sheet.paste(Image.fromarray(rendered),(384*index,0))
    sheet.save(destination/'mesh_views.jpg',quality=90)
    evidence['view_frame']='raw-A frame' if native_frame else 'artifact bounds; not native-frame or GT alignment'
    return evidence


def inspect_stage(root,stage,destination,process_ok=True):
    import numpy as np
    from PIL import Image
    destination.mkdir(parents=True,exist_ok=True)
    checks={'worker_completed':process_ok}
    evidence={}
    media=[]
    worker=root/'worker_result.json'
    if worker.exists():
        worker_result=read(worker)
        evidence['worker_result']=worker_result
        if worker_result.get('result',{}).get('diagnostic_only'):
            checks['diagnosis_is_not_stage_repair']=False
    for name,path in [('observed',root/'inputs/A_occluded.png'),('MM',root/'outputs/mm/A_completed.png')]:
        if path.exists():
            target=destination/(name+'.png')
            Image.open(path).convert('RGB').save(target)
            media.append(str(target))
    try:
        if stage=='mm':
            image=np.asarray(Image.open(root/'outputs/mm/A_completed.png').convert('RGB'))
            visible=np.asarray(Image.open(root/'inputs/A_visible_white.png').convert('RGB'))
            mask=np.asarray(Image.open(root/'inputs/occluder_mask.png'))>=128
            checks['visible_RGB_unchanged']=image.shape==visible.shape and bool(np.array_equal(image[~mask],visible[~mask]))
            evidence['white_pixels_inside_target']=int(((image.min(2)>245)&mask).sum())
            evidence['white_pixels_are_not_proof_of_a_through_hole']=True
            prompt=root/'outputs/mm/prompt.txt'
            evidence['actual_prompt']=prompt.read_text() if prompt.exists() else None
        elif stage in MESH_PATHS:
            evidence=mesh_evidence(root/'outputs'/MESH_PATHS[stage],root,destination)
            media.append(str(destination/'mesh_views.jpg'))
            checks['finite_mesh']=True
            if stage=='solid':
                checks['closed_solid']=evidence['is_volume'] and evidence['zero_area_faces']==0
            previous={'cleanup':'G4/raw.npz','solid':'official_geometry_standard/G4/raw.npz'}.get(stage)
            if stage=='trellis':
                previous='G4/decoded_before_native_cleanup.npz'
            if previous and (root/'outputs'/previous).exists():
                before=destination/'before'
                before.mkdir()
                evidence['before']=mesh_evidence(root/'outputs'/previous,root,before)
                media.append(str(before/'mesh_views.jpg'))
        elif stage=='scale':
            fitting=read(root/'outputs/scale_then_axis_v1/observation/fit.json')
            scale=read(root/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
            checks['positive_A_scale']=bool(np.isfinite(scale) and scale>0)
            evidence=dict(scale_mm_per_model_unit=scale,observation=fitting['best'])
            overlay=root/'reports/scale_then_axis_v1/observation/contour_overlay.png'
            if overlay.exists():
                target=destination/'scale_overlay.png'
                Image.open(overlay).save(target)
                media.append(str(target))
        elif stage=='candidates':
            frozen=read(root/'outputs/agent_frozen/candidates.json')
            candidates=frozen['candidates']
            checks['supported_A_candidates']=bool(candidates) and len(candidates)<=4 and all(
                row.get('local_support_verified') is True and row.get('B_used_for_location') is False and row.get('GT_used') is False for row in candidates)
            evidence['candidates']=[{key:value for key,value in row.items() if key not in ('intervals_mm','source_files')} for row in candidates]
        elif stage in ('repair','assembly'):
            summary=read(root/'outputs'/('stage_'+stage)/'results.json')
            checks['validated_'+stage]=bool(summary['passed'])
            evidence=summary
            for index,row in enumerate(summary['candidates'][:4]):
                filename=row.get('A_model') if stage=='repair' else row.get('assembly')
                if filename and Path(filename).exists():
                    preview=destination/('candidate_%02d'%index)
                    preview.mkdir()
                    mesh_evidence(Path(filename),root,preview,native_frame=False)
                    media.append(str(preview/'mesh_views.jpg'))
        else:
            raise ValueError('No independent checker registered for this stage')
    except (ValueError,KeyError,OSError,RuntimeError) as error:
        checks['valid_stage_output']=False
        evidence['error']=str(error)[:1800]
    if worker.exists():
        evidence['executor_result']=read(worker)
    provenance=root/'outputs'/('supervisor_'+stage+'_post_edit.json')
    if provenance.exists():
        evidence['post_edit_provenance']=read(provenance)
    record=dict(checks=checks,hard_pass=all(checks.values()),evidence=evidence,media=media,
                generated_output_is_not_review_acceptance=True,GT_used=False)
    save(destination/'inspection.json',record)
    return record
