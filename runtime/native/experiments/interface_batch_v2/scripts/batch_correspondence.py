"""Existing visible-appearance correspondence and ROI-first local geometry, generalized to new cases."""
from common import *
from geometry import render
from interfaces import detect
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from scipy.ndimage import binary_dilation
from roi_tracking import point_gate
from PIL import Image
import numpy as np,trimesh

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/correspondence';out.mkdir(exist_ok=False);fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];center=np.array(fit['raw_center_for_observation_only']);span=read_json(ROOT/'inputs/camera.json')['span_mm'];x=np.load(ROOT/'outputs/official_geometry_standard/G4/fit_proxy.npz');v=(x['vertices']-center)*s;f=x['faces'];rgb=Image.open(ROOT/'inputs/A_occluded.png').convert('RGB');occ=Image.open(ROOT/'inputs/occluder_mask.png');vis=Image.open(ROOT/'inputs/A_visible_mask.png');targets={}
 for n in [192,384,768]:targets[n]=(np.array(rgb.resize((n,n),Image.Resampling.BILINEAR)).astype(float),~binary_dilation(np.array(occ.resize((n,n),Image.Resampling.NEAREST))>0,iterations=max(1,round(3*n/768))),np.array(vis.resize((n,n),Image.Resampling.NEAREST))>0)
 def objective(x,R0,n):
  R=Rotation.from_rotvec(x[:3]).as_matrix()@R0;q=v@R.T;q[:,:2]+=x[3:];im,ids,_=render(q,f,{'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':n});truth,valid,visible=targets[n];area=((ids>=0)|visible)&valid;return float(abs(im.astype(float)-truth)[area].mean()/255)
 starts=[]
 for p in fit['candidates']:
  if abs(p['scale_mm_per_model_unit']/s-1)>.01:continue
  for perturb in [[0,0,0],[.6,0,0],[-.6,0,0],[0,.6,0],[0,-.6,0]]:
   R0=Rotation.from_rotvec(perturb).as_matrix()@np.array(p['observation_rotation_local_to_camera']);x=np.r_[np.zeros(3),p['observation_xy_mm']];starts.append((objective(x,R0,192),R0,x))
 dense=np.load(ROOT/'outputs/solid_repair_final/raw.npz');vv=dense['vertices'];ff=dense['faces'];records=[]
 for i,(_,R0,x) in enumerate(sorted(starts,key=lambda t:t[0])[:8]):
  bounds=[(-.85,.85)]*3+[(-3,3)]*2;res=minimize(objective,x,args=(R0,192),method='Powell',bounds=bounds,options={'maxiter':18,'xtol':.0005,'ftol':1e-5});fine=minimize(objective,res.x,args=(R0,384),method='Powell',bounds=bounds,options={'maxiter':8,'xtol':.0003,'ftol':1e-5});R=Rotation.from_rotvec(fine.x[:3]).as_matrix()@R0;xy=fine.x[3:];q=(vv-center)@R.T*s;q[:,:2]+=xy;im,ids,_=render(q,ff,{'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':768});truth,valid,visible=targets[768];pred=ids>=0;area=(pred|visible)&valid;loss=float(abs(im.astype(float)-truth)[area].mean()/255);iou=float((pred&visible&valid).sum()/max(area.sum(),1));row={'id':f'pose_{i:02d}','R':R.tolist(),'xy_mm':xy.tolist(),'RGB_MAE':loss,'visible_IoU':iou};records.append(row);Image.fromarray(im).save(out/(row['id']+'.png'));print('POSE',json.dumps(row),flush=True)
 best=min(r['RGB_MAE'] for r in records);kept=[r for r in records if r['RGB_MAE']<=best+.002 and r['visible_IoU']>=.97 and r['RGB_MAE']<=.03];trans=[];centroids=vv[ff].mean(1)
 for row in kept:
  R=np.array(row['R']);q=(centroids-center)@R.T*s;q[:,:2]+=row['xy_mm'];uv=np.column_stack([384+q[:,0]/span*768,384-q[:,1]/span*768]);ids=np.flatnonzero(point_gate(uv,occ));path=out/(row['id']+'_faces.npz');np.savez_compressed(path,support_face_ids=ids);trans.append({'id':row['id'],'faces_file':str(path),'faces_sha256':digest(path)})
 save_json(out/'observation_only.json',{'records':records,'retained':[r['id'] for r in kept],'center_native':center.tolist(),'scale':s,'span_mm':span,'assembly_pose':False})
 save_json(out/'geometry_transfer.json',{'regions':trans,'source_mesh':str(ROOT/'outputs/solid_repair_final/raw.npz'),'source_mesh_sha256':digest(ROOT/'outputs/solid_repair_final/raw.npz'),'scale_mm_per_model_unit':s,'contains_camera_or_observation_pose':False,'status':'conditional_regions' if trans else 'no_observation_consistent_region','criteria':'existing RGB loss <=.03, IoU>=.97, near-best RGB delta<=.002'})
 save_json(out/'frozen.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}})
if __name__=='__main__':main()
