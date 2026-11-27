"""Reuse regional cylinder evidence and B-radius local material edit. No whole-body center fallback."""
from common import *
from geometry import unit,basis
from interfaces import detect,topology
from resize_regional_bore import support_body,solid,mesh,radial_check
from trimesh.ray.ray_pyembree import RayMeshIntersector
import numpy as np,trimesh,traceback,copy

def main():
 isolate_prediction();out=ROOT/'outputs/regional_edit';out.mkdir(exist_ok=False);tf=read_json(ROOT/'outputs/correspondence/geometry_transfer.json');assert not tf['contains_camera_or_observation_pose'];s=tf['scale_mm_per_model_unit'];r=read_json(ROOT/'inputs/B_fit.json')['radius_mm'];expected=1 if read_json(ROOT/'inputs/observation.json')['interface_class']=='single_wall' else 2
 def guard(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve()
   if p.name in ['fit.json','observation_only.json','camera.json','ground_truth.json'] or p.suffix in ['.png','.jpg']:raise PermissionError('Geometry editing cannot read observation pose or image')
 sys.addaudithook(guard)
 x=np.load(tf['source_mesh']);m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);srcx=np.load(ROOT/'outputs/official_geometry_standard/G4/raw.npz');original=trimesh.Trimesh(srcx['vertices']*s,srcx['faces'],process=False);pitch=s/1024;records=[];candidates=[]
 for region in tf['regions']:
  assert digest(region['faces_file'])==region['faces_sha256'];ids=np.load(region['faces_file'])['support_face_ids']
  if len(ids)<80:records.append({'region':region['id'],'status':'insufficient_surface'});continue
  local=m.submesh([ids],append=True,repair=False);found,diag=detect(local,r,expected);good=[c for c in found if c['matches_requested_class']];records.append({'region':region['id'],'status':'one_supported_local_axis' if len(good)==1 else 'unresolved','candidates':found,'diagnostics':diag});print('LOCAL',region['id'],len(good),flush=True)
  if len(good)!=1:continue
  c=good[0];c['region_ids']=[region['id']];dup=None
  for other in candidates:
   a=unit(other['axis']);d=np.array(c['origin_mm'])-other['origin_mm']
   if abs(a@unit(c['axis']))>.999 and np.linalg.norm(d-a*(d@a))<.1*r:dup=other;break
  if dup:dup['region_ids'].append(region['id'])
  else:candidates.append(c)
 results=[];base=solid(m)
 for i,c in enumerate(candidates):
  sub=out/f'candidate_{i:02d}';sub.mkdir();row={'id':sub.name,'candidate':c,'status':'pending','B_radius_mm':r,'GT_used':False,'assembly_pose_solved':False}
  try:
   a=unit(c['axis']);o=np.array(c['origin_mm']);P=basis(a);theta=np.arange(16)*2*np.pi/16;offs=np.vstack([np.zeros((1,3)),.5*c['fitted_radius_mm']*(np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1])]);z=(m.vertices-o)@a;starts=o+offs+a*(z.min()-np.linalg.norm(m.extents));dirs=np.broadcast_to(a,starts.shape);oldblock=RayMeshIntersector(original).intersects_any(starts,dirs);newblock=RayMeshIntersector(m).intersects_any(starts,dirs)
   if np.any(~oldblock&newblock):raise ValueError('Material repair blocked an originally clear local bore corridor')
   edited=base;checks=[];bodies=[]
   for interval in c['wall_intervals_mm']:
    part=copy.deepcopy(c);part['wall_intervals_mm']=[interval];before=radial_check(m,part,r)
    if before['wall_hit_fraction']<.95:raise ValueError('Incomplete local wall: no reliable resize')
    body,info,_,_=support_body(m,part,r,pitch);T=np.eye(4);T[:3,:3]=basis(a);T[:3,3]=o+a*np.mean(info['median_endpoints_mm']);height=max(info['back_depth_range_mm'])-min(info['front_depth_range_mm'])+4*pitch;cut=trimesh.creation.cylinder(radius=r,height=height,sections=256,transform=T)
    if before['median_radius_mm']>r:edited=edited+solid(body);method='add_material_and_ream'
    else:method='local_subtractive_ream'
    edited=edited-solid(cut);checks.append({'interval_mm':interval,'before':before,'support':info,'method':method});bodies.append(body)
   result=mesh(edited);top=topology(result);assert top['is_volume'] and top['boundary_edges']==0 and top['nonmanifold_edges']==0
   for ck in checks:
    part=copy.deepcopy(c);part['wall_intervals_mm']=[ck['interval_mm']];ck['after']=radial_check(result,part,r);assert ck['after']['wall_hit_fraction']==1 and abs(ck['after']['median_radius_mm']-r)<.002
   theta=np.arange(32)*2*np.pi/32;offs=np.vstack([np.zeros((1,3)),.98*r*(np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1])]);starts=o+offs+a*(z.min()-np.linalg.norm(m.extents));blocked=RayMeshIntersector(result).intersects_any(starts,np.broadcast_to(a,starts.shape));assert not blocked.any()
   added=mesh(edited-base);removed=mesh(base-edited);np.savez_compressed(sub/'mesh_mm.npz',vertices=result.vertices,faces=result.faces)
   for name,obj in [('added',added),('removed',removed)]:np.savez_compressed(sub/(name+'_mm.npz'),vertices=obj.vertices,faces=obj.faces)
   portable=mesh(edited.simplify(1e-5));portable.apply_scale(.001);portable.export(sub/'A_edited.glb');reload=trimesh.load(sub/'A_edited.glb',force='mesh',process=False);assert reload.is_volume and (reload.area_faces==0).sum()==0
   row.update(status='edited_conditional_candidate_pending_spatial_validation',wall_checks=checks,topology=top,added_volume_mm3=float(added.volume),removed_volume_mm3=float(removed.volume),through_rays_clear=33,model=str(sub/'A_edited.glb'),mesh=str(sub/'mesh_mm.npz'),GLB_units='metres')
  except Exception as e:row.update(status='edit_inapplicable_or_failed',reason=str(e));traceback.print_exc()
  save_json(sub/'result.json',row);results.append(row)
 record={'status':'conditional_edits_pending_spatial_validation' if any(r['status'].startswith('edited_') for r in results) else 'no_supported_edit','source_mesh':tf['source_mesh'],'scale_mm_per_model_unit':s,'local_regions':records,'candidates':results,'unique_supported_axis':len(candidates)==1,'assembly_pose_solved':False,'GT_used':False};save_json(out/'prediction.json',record);save_json(out/'frozen_prediction.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}});print('REGIONAL_COMPLETE',record['status'],flush=True)
if __name__=='__main__':main()
