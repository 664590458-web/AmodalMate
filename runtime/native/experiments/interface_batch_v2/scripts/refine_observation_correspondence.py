"""Research revision: fit observed appearance at frozen metric scale; output local IDs only."""
from common import *
from geometry import render
import numpy as np,trimesh
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from scipy.ndimage import binary_dilation

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/mask_localization_v3';rep=ROOT/'reports/mask_localization_v3';out.mkdir(exist_ok=False);rep.mkdir(exist_ok=False)
 protocol={'revision_reason':'silhouette-only poses matched wrong visible face/side; fit original observed RGB outside occlusion, not MM completion or hidden truth','scale_fixed':True,'proxy':'solid_repair_v1 simplified version; same six-view raster silhouettes as final unsimplified solid','objective':'mean absolute RGB error /255 over union of observed/rendered foreground outside occlusion dilated 3px','starts':'four metric-scale-compatible saved fits, plus +/-0.6 rad camera-x or camera-y perturbations; choose eight best coarse starts','optimization':'Powell camera rotation and image xy only; fixed scale;192 then384; final768 render','ambiguity':'retain fits within .002 absolute normalized RGB loss of best; no image pose transmitted to assembly','GT_B_used':False}
 save_json(out/'protocol.json',protocol)
 fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');cam=read_json(ROOT/'inputs/camera.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];center=np.array(fit['raw_center_for_observation_only']);src=np.load(ROOT/'outputs/solid_repair_v1/raw.npz');v=(src['vertices']-center)*s;f=src['faces'];rgb=Image.open(ROOT/'inputs/A_occluded.png').convert('RGB');occ=Image.open(ROOT/'inputs/occluder_mask.png');mask=Image.open(ROOT/'inputs/A_visible_mask.png');span=cam['span_mm'];targets={}
 for n in [192,384,768]:
  targets[n]=(np.asarray(rgb.resize((n,n),Image.Resampling.BILINEAR)).astype(float),~binary_dilation(np.asarray(occ.resize((n,n),Image.Resampling.NEAREST))>0,iterations=max(1,round(3*n/768))),np.asarray(mask.resize((n,n),Image.Resampling.NEAREST))>0)
 def objective(x,R0,n,return_im=False):
  R=Rotation.from_rotvec(x[:3]).as_matrix()@R0;q=v@R.T;q[:,:2]+=x[3:];camera={'frame':np.eye(3).tolist(),'center_mm':[0,0,0],'span_mm':span,'resolution':n};im,ids,_=render(q,f,camera);truth,valid,visible=targets[n];area=((ids>=0)|visible)&valid;loss=float(abs(im.astype(float)-truth)[area].mean()/255)
  return (loss,R,im,ids>=0) if return_im else loss
 starts=[];base=[p for p in fit['candidates'] if abs(p['scale_mm_per_model_unit']/s-1)<.01]
 for p in base:
  for perturb in [[0,0,0],[.6,0,0],[-.6,0,0],[0,.6,0],[0,-.6,0]]:
   R0=Rotation.from_rotvec(perturb).as_matrix()@np.array(p['observation_rotation_local_to_camera']);x=np.r_[np.zeros(3),p['observation_xy_mm']];starts.append((objective(x,R0,192),p['start'],perturb,R0,x))
 optimized=[]
 for i,(_,origin,perturb,R0,x) in enumerate(sorted(starts,key=lambda q:q[0])[:8]):
  bounds=[(-.85,.85)]*3+[(-3,3)]*2;res=minimize(objective,x,args=(R0,192),method='Powell',bounds=bounds,options={'maxiter':18,'xtol':.0005,'ftol':1e-5});fine=minimize(objective,res.x,args=(R0,384),method='Powell',bounds=bounds,options={'maxiter':8,'xtol':.0003,'ftol':1e-5});loss,R,im,pred=objective(fine.x,R0,768,True);truth,valid,visible=targets[768];iou=float((pred&visible&valid).sum()/((pred|visible)&valid).sum());row={'start_index':i,'saved_pose_start':origin,'perturbation':perturb,'normalized_visible_RGB_MAE':loss,'visible_mask_IoU':iou,'R':R.tolist(),'xy_mm':fine.x[3:].tolist(),'iterations':[int(res.nit),int(fine.nit)],'optimizer_success':[bool(res.success),bool(fine.success)]};optimized.append(row);Image.fromarray(im).save(rep/f'fit_{i}.png');print(json.dumps(row),flush=True)
 optimized.sort(key=lambda r:r['normalized_visible_RGB_MAE']);best=optimized[0];retained=[p for p in optimized if p['normalized_visible_RGB_MAE']<=best['normalized_visible_RGB_MAE']+.002];cs=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];oc=np.asarray(occ)>0;n=768
 for row in optimized:
  R=np.array(row['R']);found=[]
  for i,c in enumerate(cs):
   ends=np.array(c['origin_mm'])[None]+np.array([c['wall_intervals_mm'][0][0],c['wall_intervals_mm'][-1][1]])[:,None]*np.array(c['axis']);q=(ends-center*s)@R.T;q[:,:2]+=row['xy_mm'];xy=np.column_stack([q[:,0]/span*n+n/2,n/2-q[:,1]/span*n]);inside=[bool(0<=x<n and 0<=y<n and oc[int(y),int(x)]) for x,y in xy]
   if any(inside):found.append(i+1)
  row['target_hole_ids']=found
 ids=sorted({i for row in retained for i in row['target_hole_ids']});unique=len(ids)==1 and all(len(r['target_hole_ids'])==1 for r in retained);transfer={'status':'preferred_observable_correspondence' if unique else 'observation_correspondence_ambiguous','primary_candidate_id':ids[0] if unique else None,'retained_candidate_ids':ids,'scale_mm_per_model_unit':s,'candidate_source':'reports/remesh_v1/candidates.json; 1-based IDs','GT_used':False,'assembly_pose_solved':False,'contains_observation_pose':False,'selection_is_heuristic':True};save_json(out/'diagnostics.json',{'ranked_fits':optimized,'retained_start_indices':[p['start_index'] for p in retained],'best':best,'no_GT_used':True,'limitations':'synthetic shared lighting; observed appearance may be changed by generator; correspondence is a hypothesis'});save_json(out/'target_transfer.json',transfer)
 sheet=Image.new('RGB',(n*3,n+45),'white');draw=ImageDraw.Draw(sheet);bestimg=Image.open(rep/f"fit_{best['start_index']}.png");oldimg=Image.open(ROOT/'reports/mask_localization_v1/pose_7.png')
 for i,(title,img) in enumerate([('Input / hidden region excluded',rgb),('Old silhouette fit / wrong face',oldimg),('Visible-appearance fit / frozen scale',bestimg)]):sheet.paste(img,(i*n,45));draw.text((i*n+10,12),title,fill='black')
 sheet.save(rep/'comparison.jpg',quality=92);save_json(out/'frozen_prediction.json',{'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print('FINAL',json.dumps(transfer),flush=True)
if __name__=='__main__':main()
