"""Conditional holes at raw-mesh-derived support axes. No observation pose or GT."""
from common import *
from revision_edit import drill,mesh,solid
from geometry import basis,unit,render
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
import numpy as np,trimesh,traceback
OUT=ROOT/'outputs/generated_support_v2';REP=ROOT/'reports/generated_support_v2'
def main():
 isolate_prediction();allowed={OUT/'structure.json',OUT/'frozen_structure.json',ROOT/'outputs/solid_repair_final/raw.npz',ROOT/'outputs/G4/raw.npz',ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json',ROOT/'inputs/B_fit.json'};reads=[]
 def guard(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p.is_relative_to(ROOT/k) for k in ['inputs','outputs','reports','scoring_only']):
   if p.is_relative_to(OUT) or p.is_relative_to(REP):return
   if p not in allowed:raise PermissionError('Geometry editor forbids image poses, masks and GT: '+str(p))
   reads.append(str(p))
 sys.addaudithook(guard)
 for name,h in read_json(OUT/'frozen_structure.json')['files'].items():assert digest(OUT/name)==h
 prediction=read_json(OUT/'structure.json');scale=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];B=read_json(ROOT/'inputs/B_fit.json');r=B['radius_mm'];b_length=float(np.linalg.norm(np.diff(np.array(B['endpoints_mm']),axis=0)));x=np.load(ROOT/'outputs/solid_repair_final/raw.npz');m=trimesh.Trimesh(x['vertices']*scale,x['faces'],process=False);source_hash=digest(ROOT/'outputs/solid_repair_final/raw.npz');rows=[];C=basis(unit([1,1,.8]));center=(m.bounds[0]+m.bounds[1])/2;span=float(max(np.ptp((m.vertices-center)@C,axis=0)[:2])*1.18);camera={'frame':C,'center_mm':center,'span_mm':span,'resolution':640}
 # Input topology repair is used for Boolean robustness only. Axes and centers remain from raw generation.
 im,_,_=render(m.vertices,m.faces,camera);Image.fromarray(im).save(REP/'before.png');base_volume=float(m.volume)
 for g in prediction['groups']:
  dest=OUT/g['id'];dest.mkdir(exist_ok=False);c={'axis':g['axis'],'origin_mm':(np.array(g['origin_native'])*scale).tolist()};row={'id':g['id'],'support_members':g['members'],'axis_from_raw_mesh':True,'support':c,'B_radius_mm':r,'concentricity_assumption':True,'target_identity_solved':False,'assembly_pose_solved':False,'status':'pending'}
  print('START',g['id'],flush=True)
  try:
   start=time.time();result,removed,checks=drill(m,c,r,1);after=mesh(result);np.savez_compressed(dest/'mesh_mm.npz',vertices=after.vertices,faces=after.faces);np.savez_compressed(dest/'removed_mm.npz',vertices=removed.vertices,faces=removed.faces);portable=mesh(result.simplify(1e-5));portable.apply_scale(.001);portable.export(dest/'A_conditional_bore.glb');back=trimesh.load(dest/'A_conditional_bore.glb',force='mesh',process=False);assert back.is_volume and not (back.area_faces==0).any();length=float(np.ptp(checks['wall_records'][0]['median_material_interval_mm']));fraction=float(removed.volume/base_volume);row.update(status='conditional_bore_geometry_passed',checks=checks,cut_material_length_mm=length,B_shaft_segment_length_mm=b_length,B_long_enough_to_span_median_material=bool(b_length>=length),removed_volume_fraction=fraction,removed_volume_mm3=float(removed.volume),seconds=time.time()-start,model=str(dest/'A_conditional_bore.glb'))
   # Both ends must retain a material annulus. drill() checks 1.15r support and three inner-wall sections.
   row['support_ring_test']='65 axial rays at center and 1.15*B radius supported one wall before cut; bore rays clear after'
   img,_,_=render(after.vertices,after.faces,camera);Image.fromarray(img).save(REP/(g['id']+'.png'));print('PASS',g['id'],'length',length,'removed',fraction,flush=True)
  except Exception as e:
   row.update(status='conditional_edit_rejected',reason=str(e));traceback.print_exc()
  save_json(dest/'edit.json',row);rows.append(row)
 record={'status':'conditional_edits_complete' if any(r['status']=='conditional_bore_geometry_passed' for r in rows) else 'no_valid_conditional_edit','candidates':rows,'scale_mm_per_unit':scale,'source_repaired_mesh_sha256':source_hash,'raw_geometry_prediction_sha256':digest(OUT/'structure.json'),'data_files_read':sorted(set(reads)),'original_image_matching_used':False,'GT_used':False,'target_identity_solved':False,'assembly_pose_solved':False,'accepted_interface_reconstructions':0,'limitation':'geometrically valid bores under concentricity hypothesis; no proof of true hole center, observation region identity or global assembly'}
 save_json(OUT/'edit_results.json',record);save_json(OUT/'frozen_edits.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='frozen_edits.json'}})
 print('COMPLETE',record['status'],flush=True)
if __name__=='__main__':main()
