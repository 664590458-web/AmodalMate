import sys

import numpy as np
import trimesh

from paths import AGENT, PILOT, PROJECT, load, read, save


def method():
    sys.path.insert(0,str(PROJECT/'vendor/python'))
    return load('supervisor_bore',PROJECT/'methods/bore_regularization_v1/repair_bore.py')


def localized(root,operation):
    sys.path.insert(0,str(AGENT))
    runtime=load('unseen_runtime',AGENT/'unseen_runtime.py')
    runtime.ROOT=root.parent.parent
    runtime.approved=lambda case:root
    module=load('supervisor_localizer',AGENT/'unseen_geometry.py')
    result=getattr(module,operation)(root.name)
    save(root/'outputs'/('supervisor_'+operation+'.json'),result)
    return result


def repair(root):
    geometry=method()
    sys.path.insert(0,str(PILOT/'followup_repair_v2/scripts'))
    precision=load('supervisor_scaled_precision',PILOT/'followup_repair_v2/scripts/precision_bore.py')
    candidates=read(root/'outputs/agent_frozen/candidates.json')['candidates']
    fitting=read(root/'inputs/B_fit.json')
    cleanup=load('supervisor_collinear',PILOT/'followup_repair_v2/scripts/collinear_face.py')
    output=root/'outputs/stage_repair'
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for candidate in candidates[:4]:
        destination=output/candidate['id'];destination.mkdir()
        row=dict(candidate_id=candidate['id'],passed=False)
        try:
            source=geometry.load_mesh(candidate['mesh_source'],candidate['source_to_mm'])
            radius=fitting['radius_mm']
            sections=max(256,2**int(np.ceil(np.log2(np.pi/np.arccos(1-.0005/radius)))))
            def scaled_cylinder(origin,axis,radius,segment):
                placement=np.eye(4)
                placement[:3,:3]=geometry.basis(axis)
                placement[:3,3]=np.asarray(origin)+np.mean(segment)*np.asarray(axis)
                return trimesh.creation.cylinder(radius=radius,height=np.ptp(segment),sections=sections,transform=placement)
            geometry.cylinder=scaled_cylinder
            geometry.quantize_bore_safely=lambda vertices,radius,segment:precision.quantize(vertices,radius,segment,sections)
            if candidate.get('missing_bore_hypothesis'):
                if radius+.001>=candidate['support_radius_mm']:
                    raise ValueError('B exceeds frozen A support')
                transform=np.eye(4)
                transform[:3,:3]=geometry.basis(candidate['axis'])
                transform[:3,3]=np.asarray(candidate['origin_mm'])+np.mean(candidate['edit_segment_mm'])*np.asarray(candidate['axis'])
                sections=max(256,2**int(np.ceil(np.log2(np.pi/np.arccos(1-.0005/radius)))))
                cutter=geometry.solid(trimesh.creation.cylinder(radius=radius,height=np.ptp(candidate['edit_segment_mm']),sections=sections,transform=transform))
                original=geometry.solid(source);edited=original-cutter
                if abs(float(((original-edited)-cutter).volume()))>1e-6:
                    raise ValueError('Edit outside frozen cutter')
                mesh=geometry.from_solid(edited)
            else:
                support=geometry.load_mesh(candidate['support_mesh'])
                mesh,bounds=geometry.bounded_edit(source,support,candidate['origin_mm'],candidate['axis'],radius,candidate['edit_segment_mm'])
                row['edit_bounds']=bounds
            if np.any(mesh.area_faces==0):
                mesh,report=cleanup.repair(mesh)
                row['known_collinear_fix']=report
            geometry.require_volume(mesh)
            np.savez_compressed(destination/'edited_mm.npz',vertices=mesh.vertices,faces=mesh.faces)
            exported=geometry.export_safe(mesh,candidate['origin_mm'],candidate['axis'],radius,
                candidate['edit_segment_mm'],candidate['wall_segment_mm'],destination)
            row.update(passed=exported['passed'],A_model=exported['path'],export=exported)
        except (ValueError,RuntimeError,AssertionError) as error:
            row['reason']=str(error)
        rows.append(row)
    result=dict(passed=any(row['passed'] for row in rows),candidates=rows,GT_used=False,
                stage='repair_only_no_pose_search',visible_protection='deferred_not_passed')
    save(output/'results.json',result)
    return result


def assemble(root):
    geometry=method()
    experiment=load('experiment',PILOT/'missing_bore_v1/scripts/experiment.py')
    experiment.save=save
    load('common',PILOT/'scripts/common.py')
    search=load('supervisor_search',PILOT/'scripts/search.py')
    construction=load('supervisor_assembly_export',PILOT/'missing_bore_v1/scripts/construct.py')
    candidates={row['id']:row for row in read(root/'outputs/agent_frozen/candidates.json')['candidates']}
    repairs=read(root/'outputs/stage_repair/results.json')['candidates']
    fitting=read(root/'inputs/B_fit.json')
    mating=trimesh.load(root/'inputs/B_full.ply',force='mesh',process=False)
    output=root/'outputs/stage_assembly';output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for repaired in repairs:
        if not repaired['passed']:
            continue
        candidate=candidates[repaired['candidate_id']]
        destination=output/candidate['id'];destination.mkdir()
        model=trimesh.load(repaired['A_model'],force='mesh',process=False);model.apply_scale(1000)
        interval,evaluate,placement=search.geometry_evaluator(model,mating,fitting,candidate,True)
        poses=search.pose_search(interval,evaluate)
        save(destination/'poses.json',poses)
        row=dict(candidate_id=candidate['id'],static_pass=False,evaluations_count=poses['evaluations_count'])
        if poses['best'] and poses['best']['static_pass']:
            row.update(construction.assembly_export(repaired['A_model'],mating,candidate,fitting,poses['best'],placement,geometry,search,destination))
        rows.append(row)
    result=dict(passed=any(row['static_pass'] for row in rows),candidates=rows,GT_used=False,
                total_evaluations=sum(row['evaluations_count'] for row in rows),visible_protection='deferred_not_passed')
    if result['total_evaluations']>1248:
        raise ValueError('Pose budget exceeded')
    save(output/'results.json',result)
    return result


def known(root,entry,options,stage):
    geometry=method()
    operation=entry['operation']
    if operation in ('localize_missing','localize_existing'):
        return localized(root,'prepare_missing' if operation=='localize_missing' else 'prepare_existing')
    if operation in ('bore','precision','scaled_precision'):
        return repair(root)
    from checks import MESH_PATHS
    source=root/'outputs'/MESH_PATHS.get(stage,'solid_repair_final/raw.npz')
    arrays=np.load(source)
    mesh=trimesh.Trimesh(arrays['vertices'],arrays['faces'],process=False)
    if operation=='collinear':
        if stage=='repair':
            raise ValueError('Collinear repair must target solid geometry upstream; rollback to solid rather than silently edit an accepted ancestor')
        repairer=load('supervisor_known_collinear',entry['code_path'])
        mesh,result=repairer.repair(mesh)
        np.savez_compressed(source,vertices=mesh.vertices,faces=mesh.faces)
        return result
    reference=options.get('reference')
    if reference is None:
        raise ValueError('A-only reference evidence required; not a license to invent another repair')
    scale_path=root/'outputs/scale_then_axis_v1/observation/scale_only.json'
    scale=read(scale_path)['scale_mm_per_model_unit'] if scale_path.exists() else 1.
    if operation=='shell':
        selector=load('supervisor_known_shell',entry['code_path'])
        result,candidate=selector.select(mesh.vertices,mesh.faces,scale,reference)
        if candidate is None:
            raise ValueError('Known shell selector rejected: '+str(result.get('reason')))
        np.savez_compressed(source,vertices=candidate['vertices'],faces=candidate['faces'])
        if stage=='cleanup':
            proxy=trimesh.Trimesh(candidate['vertices'],candidate['faces'],process=False).convex_hull
            np.savez_compressed(source.parent/'fit_proxy.npz',vertices=proxy.vertices,faces=proxy.faces)
        return result
    if operation=='exact_rays':
        rayset=reference.get('rays',[])
        if not rayset or len(rayset)>128:
            raise ValueError('1..128 explicit A-only rays required')
        results=[geometry.ray_hits(mesh.vertices*scale,mesh.faces,row['origin_mm'],row['axis']).tolist() for row in rayset]
        return dict(diagnostic_only=True,hits_mm=results,repair_performed=False)
    raise ValueError('No registered executor')
