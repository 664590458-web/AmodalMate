"""CPU assembly feasibility using only frozen generated A and complete B.
No image-pose or hidden A truth; centered display is not pose inference.
"""
from common import *
from geometry import unit,basis
from resize_regional_bore import solid,mesh
from scipy.spatial.transform import Rotation
import numpy as np,trimesh

OUT=ROOT/'outputs/regional_assembly_v1'
def intersect(a,b):
 v=a^b
 if str(v.status())!='Error.NoError':raise ValueError(str(v.status()))
 return max(0.,float(v.volume()))
def main():
 isolate_prediction()
 def guard(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve()
   if p.name in ['fit.json','observation_only.json','regions.json','camera.json','ground_truth.json'] or p.suffix.lower() in ['.png','.jpg']:raise PermissionError('Assembly may not read image pose or truth')
 sys.addaudithook(guard)
 OUT.mkdir(exist_ok=False)
 src=ROOT/'outputs/regional_bore_resize_v3';ex=read_json(src/'portable_exports.json');pred=read_json(src/'prediction.json');assert read_json(src/'accepted_result.json')['status']=='accepted_conditional_local_bore_resize'
 protocol={'frame':'B own independent CAD coordinate frame','source_A':'accepted portable GLBs; no further shape editing','hypotheses':'04 and05; both normal signs; four fixed display rolls each','roll_degrees':[0,90,180,270],'display_position':'shaft segment midpoint, visualization convention only','shaft_coverage':'entire local bore length lies inside shaft interval','numerical_radial_tolerance_mm':.001,'numerical_overlap_volume_epsilon_mm3':1e-6,'tolerance_test':'B radially inset by .001 mm only in collision diagnostic; displayed B unchanged','path_test':'continuous convex swept volume of B relative to fixed A, from each axial entry side','GT_used':False,'image_pose_used':False,'physical_simulation':False,'zero_physical_clearance':True}
 save_json(OUT/'protocol.json',protocol)
 B=trimesh.load(ROOT/'inputs/B_full.ply',process=False);bf=read_json(ROOT/'inputs/B_fit.json');a=unit(bf['axis']);o=np.array(bf['origin_mm']);r=bf['radius_mm'];ends=(np.array(bf['endpoints_mm'])-o)@a;lo,hi=sorted(ends);q=B.vertices-o;z=q@a;rad=np.linalg.norm(q-z[:,None]*a,axis=1)
 assert B.is_volume and B.is_convex
 assert np.allclose([z.min(),z.max()],[lo,hi],atol=1e-4) and rad.max()<r+1e-5
 Bin=B.copy();Bin.vertices=o+z[:,None]*a+(q-z[:,None]*a)*(r-.001)/r
 bsolid=solid(B);bisolid=solid(Bin);records=[];models=[]
 save_json(OUT/'B_structure.json',{'bounds_mm':B.bounds.tolist(),'shaft_interval_mm':[lo,hi],'shaft_length_mm':hi-lo,'radius_mm':r,'radial_range_mm':[float(rad.min()),float(rad.max())],'vertices':len(B.vertices),'faces':len(B.faces),'constant_convex_prism':True,'shoulder_present':False})
 for p,e in zip(pred['rows'],ex['records']):
  hid=p['id'];assert hid==e['id'] and digest(e['path'])==e['sha256'];A=trimesh.load(e['path'],force='mesh',process=False);A.apply_scale(1000);aa=unit(p['fixed_axis']);oa=np.array(p['fixed_origin_mm']);wall=np.array(p['support']['median_endpoints_mm']);mid=wall.mean();half=np.ptp(wall)/2;center=oa+aa*mid
  for sign in [1,-1]:
   for roll in protocol['roll_degrees']:
    tag=f'{hid}_'+('plus' if sign==1 else 'minus')+f'_roll{roll:03d}';R=Rotation.from_rotvec(a*np.deg2rad(roll)).as_matrix()@basis(a*sign)@basis(aa).T;t=o-R@center
    placed=A.copy();placed.vertices=A.vertices@R.T+t;asol=solid(placed)
    interval=[float(lo+half),float(hi-half)];tests=[]
    for pos in [interval[0],0.,interval[1]]:
     # Holding A at midpoint and translating B is exactly equivalent for collision.
     b=B.copy();b.apply_translation(-pos*a);bi=Bin.copy();bi.apply_translation(-pos*a)
     tests.append({'A_center_axial_mm':pos,'intersection_mm3':intersect(asol,solid(b)),'inset_B_intersection_mm3':intersect(asol,solid(bi))})
    az=(placed.vertices-o)@a;path=[]
    for side,start in [('negative',float(lo-az.max()-1)),('positive',float(hi-az.min()+1))]:
     swept=trimesh.Trimesh(vertices=np.vstack([B.vertices,B.vertices-start*a]),process=False).convex_hull
     sweptin=trimesh.Trimesh(vertices=np.vstack([Bin.vertices,Bin.vertices-start*a]),process=False).convex_hull
     raw=intersect(asol,solid(swept));interior=intersect(asol,solid(sweptin));path.append({'entry':side,'start_A_center_axial_mm':start,'end_A_center_axial_mm':0.,'swept_intersection_mm3':raw,'inset_swept_intersection_mm3':interior,'clear_with_0_001mm_radial_tolerance':interior<=1e-6})
    row={'id':tag,'hypothesis':hid,'normal_sign':sign,'roll_degrees':roll,'A_to_B_R':R.tolist(),'A_to_B_t_mm':t.tolist(),'full_shaft_coverage_center_interval_mm':interval,'coverage_interval_length_mm':interval[1]-interval[0],'bore_length_mm':2*half,'position_tests':tests,'continuous_paths':path,'feasible_with_numerical_tolerance':all(x['inset_B_intersection_mm3']<=1e-6 for x in tests) and all(x['clear_with_0_001mm_radial_tolerance'] for x in path),'assembly_position_identified':False,'roll_identified':False,'face_sign_identified':False}
    records.append(row);print('ASSEMBLY',tag,'raw',max(x['intersection_mm3'] for x in tests),'path raw',max(x['swept_intersection_mm3'] for x in path),'accepted',row['feasible_with_numerical_tolerance'],flush=True)
    # Deliver both signs for each hole correspondence, use roll0 only as display convention.
    if roll==0:
     sub=OUT/tag;sub.mkdir();scene=trimesh.Scene();ag=placed.copy();bg=B.copy();ag.apply_scale(.001);bg.apply_scale(.001);ag.visual.face_colors=[104,158,209,255];bg.visual.face_colors=[235,158,48,255];scene.add_geometry(ag,node_name='A_generated_resized',geom_name='A');scene.add_geometry(bg,node_name='B_complete_fixed',geom_name='B');scene.export(sub/'assembly.glb');np.savez_compressed(sub/'A_placed_mm.npz',vertices=placed.vertices,faces=placed.faces);save_json(sub/'placement.json',row);models.append({'id':tag,'path':str(sub/'assembly.glb'),'units':'metres','display_position':'midpoint only'})
 save_json(OUT/'results.json',{'protocol':protocol,'records':records,'models':models,'source_B_sha256':digest(ROOT/'inputs/B_full.ply'),'source_A_exports_sha256':digest(src/'portable_exports.json'),'all_tested_feasible_with_numerical_tolerance':all(x['feasible_with_numerical_tolerance'] for x in records),'unique_pose_claimed':False})
 save_json(OUT/'frozen_prediction.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}})
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
