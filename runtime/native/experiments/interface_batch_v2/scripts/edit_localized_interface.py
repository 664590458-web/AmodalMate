"""Apply B-radius subtraction to frozen image-localized interface hypotheses, in A-local coordinates."""
from common import *
from geometry import unit,basis
from interfaces import topology
import numpy as np,trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

def radial_check(mesh,c,r):
 a=unit(c['axis']);o=np.array(c['origin_mm']);P=basis(a);lo=c['wall_intervals_mm'][0][0];hi=c['wall_intervals_mm'][-1][1];theta=np.arange(128)*2*np.pi/128;dirs=np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1];origins=np.concatenate([np.broadcast_to(o+a*z,(128,3)) for z in np.linspace(lo+.2*(hi-lo),hi-.2*(hi-lo),3)]);directions=np.tile(dirs,(3,1));ray=RayMeshIntersector(mesh);hit,idx,_=ray.intersects_location(origins,directions,multiple_hits=False);dist=np.full(384,np.nan);dist[idx]=np.linalg.norm(hit-origins[idx],axis=1);valid=np.isfinite(dist)&(dist<2*r);good=dist[valid]
 return {'sections':3,'rays_per_section':128,'wall_hit_fraction':float(valid.mean()),'median_radius_mm':float(np.median(good)) if len(good) else None,'p05_radius_mm':float(np.percentile(good,5)) if len(good) else None,'p95_radius_mm':float(np.percentile(good,95)) if len(good) else None,'min_radius_mm':float(good.min()) if len(good) else None,'max_radius_mm':float(good.max()) if len(good) else None,'section_wall_hit_fractions':valid.reshape(3,128).mean(1).tolist()}

def main():
 isolate_prediction();out=ROOT/'outputs/localized_interface_v1';out.mkdir(exist_ok=False);targetdir=ROOT/'outputs/mask_localization_v3';frozen=read_json(targetdir/'frozen_prediction.json')
 for name,h in frozen['files'].items():assert digest(targetdir/name)==h
 # Only discrete local IDs pass from correspondence. Observation rotations/translations are forbidden here.
 transfer=read_json(targetdir/'target_transfer.json');assert not transfer['contains_observation_pose'];src=ROOT/'outputs/solid_repair_final/raw.npz';bpath=ROOT/'inputs/B_fit.json';cs=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];s=transfer['scale_mm_per_model_unit'];info=read_json(ROOT/'outputs/solid_repair_final/repair.json');pitch=info['pitch_mm']
 def deny_pose(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve()
   if p.name in ['fit.json','camera.json','diagnostics.json'] or p.suffix.lower() in ['.png','.jpg']:raise PermissionError('Geometry edit may not read image pose or image: '+str(p))
 sys.addaudithook(deny_pose)
 x=np.load(src);mesh=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);assert mesh.is_volume;B=read_json(bpath);r=B['radius_mm'];protocol={'zero_clearance':True,'B_fields_used':['radius_mm'],'candidate_axis_and_origin_from_A':True,'no_B_assembly_translation_or_image_pose':True,'oversize_rule':'no subtraction if median bore radius exceeds B radius by more than one repair voxel; comparable radii are tolerance-level edits, not recovery of absent hole','cutter_length':'local supporting-wall interval plus 2 repair voxels on each end; no GT depth','sections':256,'prediction_frozen_before_scoring':True};save_json(out/'protocol.json',protocol);records=[]
 for cid in transfer['retained_candidate_ids']:
  c=cs[cid-1];before=radial_check(mesh,c,r);row={'candidate_id':cid,'primary':cid==transfer['primary_candidate_id'],'source_candidate':c,'before':before,'B_radius_mm':r,'repair_pitch_mm':pitch,'status':'pending','assembly_solved':False};print('BEFORE',cid,json.dumps(before),flush=True)
  if before['wall_hit_fraction']<.95:row.update(status='inapplicable_incomplete_wall');records.append(row);continue
  if before['median_radius_mm']>r+pitch:row.update(status='inapplicable_oversized_hole');records.append(row);continue
  a=unit(c['axis']);o=np.array(c['origin_mm']);lo=c['wall_intervals_mm'][0][0];hi=c['wall_intervals_mm'][-1][1];T=np.eye(4);T[:3,:3]=basis(a);T[:3,3]=o+a*(lo+hi)/2;cutter=trimesh.creation.cylinder(radius=r,height=hi-lo+4*pitch,sections=256,transform=T)
  edited=trimesh.boolean.difference([mesh,cutter],engine='manifold');assert edited.is_volume;after=radial_check(edited,c,r);removed=float(mesh.volume-edited.volume);sub=out/f'candidate_{cid:02d}';sub.mkdir();np.savez_compressed(sub/'mesh_mm.npz',vertices=edited.vertices,faces=edited.faces);g=edited.copy();g.apply_scale(.001);g.export(sub/'A_edited.glb');reload=trimesh.load(sub/'A_edited.glb',force='mesh',process=False);assert reload.is_volume
  row.update(status='edited_local_hypothesis',edit_interpretation='tolerance_level_cleanup_existing_hole' if abs(before['median_radius_mm']-r)<=pitch else 'enlarged_undersized_existing_hole',after=after,topology=topology(edited),zero_area_faces=int((edited.area_faces==0).sum()),removed_volume_mm3=removed,relative_removed_volume=removed/mesh.volume,model=str(sub/'A_edited.glb'),mesh=str(sub/'mesh_mm.npz'),GLB_units='metres',source_cutter_diameter_mm=2*r,global_assembly_error_mm=None)
  records.append(row);save_json(sub/'result.json',row);print('AFTER',cid,json.dumps({k:row[k] for k in ['status','edit_interpretation','after','removed_volume_mm3','zero_area_faces']}),flush=True)
 result={'status':'local_hypotheses_evaluated','source_sha256':digest(src),'localization_frozen_sha256':digest(targetdir/'frozen_prediction.json'),'scale_mm_per_model_unit':s,'target_transfer':transfer,'B_diameter_mm':2*r,'before_topology':topology(mesh),'records':records,'GT_used':False,'observation_pose_used':False,'assembly_pose_solved':False};save_json(out/'prediction.json',result);save_json(out/'frozen_prediction.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}});print('EDIT_COMPLETE',flush=True)
if __name__=='__main__':main()
