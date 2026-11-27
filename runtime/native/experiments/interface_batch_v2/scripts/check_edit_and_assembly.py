from common import *
from geometry import unit,basis,render
from roi_tracking import point_gate
from resize_regional_bore import solid
from scipy.spatial.transform import Rotation
from PIL import Image
import numpy as np,trimesh

def main():
 isolate_prediction();source=ROOT/'outputs/regional_edit';out=ROOT/'outputs/assembly';out.mkdir(exist_ok=False)
 for n,h in read_json(source/'frozen_prediction.json')['files'].items():assert digest(source/n)==h
 pred=read_json(source/'prediction.json');obs=read_json(ROOT/'outputs/correspondence/observation_only.json');poses={r['id']:r for r in obs['records']};mask=Image.open(ROOT/'inputs/occluder_mask.png').convert('L');outside=np.array(mask)==0;s=pred['scale_mm_per_model_unit'];original=np.load(pred['source_mesh']);v=original['vertices']*s;f=original['faces'];center=np.array(obs['center_native'])*s
 checked=[];models=[];B=trimesh.load(ROOT/'inputs/B_full.ply',process=False);bf=read_json(ROOT/'inputs/B_fit.json');ba=unit(bf['axis']);bo=np.array(bf['origin_mm']);br=bf['radius_mm'];shaft=np.sort((np.array(bf['endpoints_mm'])-bo)@ba);q=B.vertices-bo;bz=q@ba;Bin=B.copy();Bin.vertices=bo+bz[:,None]*ba+(q-bz[:,None]*ba)*max(0.,1-.001/br)
 for row in pred['candidates']:
  if not row['status'].startswith('edited_'):continue
  sub=source/row['id'];x=np.load(sub/'mesh_mm.npz');A=trimesh.Trimesh(x['vertices'],x['faces'],process=False);spatial=[]
  for rid in row['candidate']['region_ids']:
   p=poses[rid];R=np.array(p['R']);xy=p['xy_mm'];span=obs['span_mm']
   def observe(vertices):
    q=(vertices-center)@R.T;q[:,:2]+=xy;return q
   outside_vertices=0
   for name in ['added','removed']:
    d=np.load(sub/(name+'_mm.npz'));qq=observe(d['vertices'])
    if not len(qq):continue
    uv=np.column_stack([384+qq[:,0]/span*768,384-qq[:,1]/span*768]);outside_vertices+=int((~point_gate(uv,mask)).sum())
   cam={'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':768};_,i0,z0=render(observe(v),f,cam);_,i1,z1=render(observe(A.vertices),A.faces,cam);both=outside&(i0>=0)&(i1>=0);diff=float(abs(z0[both]-z1[both]).max()) if both.any() else 0.;sil=int((outside&((i0>=0)!=(i1>=0))).sum());spatial.append({'region':rid,'changed_vertices_outside_ROI':outside_vertices,'outside_silhouette_changed_pixels':sil,'outside_max_depth_change_mm':diff,'passed':outside_vertices==0 and sil==0 and diff<.001})
  rec={'candidate':row['id'],'spatial_checks':spatial,'assembly_tests':[],'accepted_spatial':any(r['passed'] for r in spatial),'unique_assembly_pose':False}
  if not rec['accepted_spatial']:checked.append(rec);continue
  c=row['candidate'];aa=unit(c['axis']);ao=np.array(c['origin_mm']);ends=np.array([row['wall_checks'][0]['support']['median_endpoints_mm'][0],row['wall_checks'][-1]['support']['median_endpoints_mm'][1]]);mid=ends.mean();half=np.ptp(ends)/2;interval=[float(shaft[0]+half),float(shaft[1]-half)];rec['full_coverage_center_interval_mm']=interval
  if interval[0]>interval[1]:rec['status']='shaft_segment_too_short_for_full_bore_coverage';checked.append(rec);continue
  for sign in [1,-1]:
   for roll in [0,90,180,270]:
    R=Rotation.from_rotvec(ba*np.radians(roll)).as_matrix()@basis(sign*ba)@basis(aa).T;offset=bo+ba*shaft.mean()-R@(ao+aa*mid);placed=A.copy();placed.vertices=A.vertices@R.T+offset;man=solid(placed);raw=float((man^solid(B)).volume());inset=float((man^solid(Bin)).volume());z=(placed.vertices-bo)@ba;paths=[]
    for name,start in [('negative',shaft[0]-z.max()-1),('positive',shaft[1]-z.min()+1)]:
     vals=[]
     for t in np.linspace(start,0,9):
      b=Bin.copy();b.apply_translation(-t*ba);vals.append(max(0.,float((man^solid(b)).volume())))
     paths.append({'entry':name,'sampled_positions':9,'max_inset_overlap_mm3':max(vals),'sampled_clear':max(vals)<=1e-6})
    test={'normal_sign':sign,'roll_deg':roll,'raw_intersection_mm3':raw,'inset_intersection_mm3':inset,'position_feasible_with_0_001mm_tolerance':inset<=1e-6,'sampled_paths':paths,'A_to_B_R':R.tolist(),'A_to_B_t_mm':offset.tolist()};rec['assembly_tests'].append(test)
    if roll==0:
     tag=row['id']+('_plus' if sign==1 else '_minus');g=trimesh.Trimesh(placed.vertices*.001,placed.faces,process=False);g.visual.face_colors=[100,160,215,255];b=B.copy();b.apply_scale(.001);b.visual.face_colors=[235,155,45,255];scene=trimesh.Scene();scene.add_geometry(g,geom_name='A');scene.add_geometry(b,geom_name='B');path=out/(tag+'.glb');scene.export(path);models.append({'id':tag,'model':str(path),'feasible':test['position_feasible_with_0_001mm_tolerance'],'display_position_only':True})
  rec['status']='tested_multiple_conditional_poses';checked.append(rec)
 result={'status':'completed','records':checked,'models':models,'geometry_predictions_frozen_before_observation_check':True,'GT_used':False,'unique_assembly_pose':False,'path_check':'9 positions each direction, not continuous proof','numerical_radial_tolerance_mm':.001};save_json(out/'results.json',result);save_json(out/'frozen.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}});print('ASSEMBLY_CHECK_COMPLETE',len(models),flush=True)
if __name__=='__main__':main()
