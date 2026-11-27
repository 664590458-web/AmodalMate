from common import *
from geometry import render,unit
import numpy as np,trimesh,csv
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw

def rigid(X,Y):
 xc=X.mean(0);yc=Y.mean(0);u,_,vt=np.linalg.svd((X-xc).T@(Y-yc));R=vt.T@u.T
 if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
 return R,yc-R@xc

def align_visible(m,target,fit,cam,scale):
 tree=cKDTree(m.vertices);C=np.array(cam['frame']);center=np.array(fit['raw_center_for_observation_only'])*scale;ans=[]
 # All starts come from observation fits, and are ranked ONLY by fixed visible external points.
 for c in fit['candidates']:
  R=C@np.array(c['observation_rotation_local_to_camera']);t=C@np.r_[c['observation_xy_mm'],0.]-R@center
  for _ in range(35):
   local=(target-t)@R;dist,ind=tree.query(local,workers=4);keep=dist<=np.quantile(dist,.9);src=m.vertices[ind[keep]];dst=target[keep];Rnew,tnew=rigid(src,dst)
   delta=np.linalg.norm(tnew-t)+np.linalg.norm(Rnew-R);R,t=Rnew,tnew
   if delta<1e-5:break
  dist,_=tree.query((target-t)@R,workers=4)
  ans.append({'R':R.tolist(),'t':t.tolist(),'median_mm':float(np.median(dist)),'p95_mm':float(np.percentile(dist,95)),'trimmed_rmse_mm':float(np.sqrt(np.mean(np.sort(dist)[:int(.9*len(dist))]**2))),'observation_start':c['start']})
 ans.sort(key=lambda x:x['trimmed_rmse_mm']);best=ans[0];tol=max(.02,.02*best['trimmed_rmse_mm']);near=[x for x in ans if x['trimmed_rmse_mm']<=best['trimmed_rmse_mm']+tol];Rb=np.array(best['R']);tb=np.array(best['t']);ambiguous=False
 for x in near:
  angle=Rotation.from_matrix(np.array(x['R'])@Rb.T).magnitude()*180/np.pi
  if angle>10 or np.linalg.norm(np.array(x['t'])-tb)>.02*np.linalg.norm(m.extents):ambiguous=True
 reliable=bool((not ambiguous) and best['p95_mm']<.03*np.linalg.norm(m.extents))
 return {'best':best,'candidates':ans,'near_best_count':len(near),'ambiguous':ambiguous,'reliable_for_interface_metrics':reliable,'scale_frozen':True,'target':'visible outside-occluder surface points only','residual':'nearest dense mesh vertex approximation, not exact continuous surface distance'}

def main():
 out=ROOT/'outputs/interfaces';frozen=read_json(out/'frozen_prediction.json')
 for name,h in frozen['files'].items():assert digest(out/name)==h
 pred=read_json(out/'prediction.json');x=np.load(out/'A_uncut.npz');m=trimesh.Trimesh(x['vertices'],x['faces'],process=False);visible=np.load(ROOT/'scoring_only/visible_points.npz')['points'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');cam=read_json(ROOT/'scoring_only/camera.json');scale=pred['scale_only']['scale_mm_per_model_unit'];gt=read_json(ROOT/'scoring_only/ground_truth.json')
 alignment=align_visible(m,visible,fit,cam,scale);R=np.array(alignment['best']['R']);t=np.array(alignment['best']['t']);reliable=alignment['reliable_for_interface_metrics'];ga=unit(gt['hole_axis']);gm=np.array(gt['mouths_mm']);gc=gm.mean(0);rows=[]
 base_tree=cKDTree(m.vertices@R.T+t);base_dist=base_tree.query(visible,workers=4)[0]
 for c in pred['candidates']:
  row={'candidate':c['id'],'status':c['status'],'target_identity':'unresolved','GT_matching_used_for_selection':False,'predicted_wall_count':c['wall_count'],'fitted_diameter_mm':2*c['fitted_radius_mm'],'cut_diameter_mm':2*c['cut_radius_mm'] if 'cut_radius_mm' in c else None,'GT_diameter_mm':gt['diameter_mm'],'axis_error_deg':None,'axis_line_offset_mm':None,'mouth_mean_error_mm':None,'visible_distance_increase_mean_mm':None,'visible_points_worsened_fraction':None}
  if reliable:
   a=unit(R@np.array(c['axis']));o=R@np.array(c['origin_mm'])+t;delta=o-gc
   row['axis_error_deg']=float(np.degrees(np.arccos(np.clip(abs(a@ga),0,1))));row['axis_line_offset_mm']=float(np.linalg.norm(delta-ga*(delta@ga)))
   if c['wall_count']==gt['wall_count']:
    ends=np.array([np.array(c['origin_mm'])+np.array(c['axis'])*z for interval in c['wall_intervals_mm'] for z in interval])@R.T+t;ends=ends[np.argsort(ends@ga)];truth=gm[np.argsort(gm@ga)];row['mouth_mean_error_mm']=float(np.linalg.norm(ends-truth,axis=1).mean())
  if c['status']=='edited_hypothesis':
   y=np.load(out/(c['id']+'.npz'));dist=cKDTree(y['vertices']@R.T+t).query(visible,workers=4)[0];row['visible_distance_increase_mean_mm']=float((dist-base_dist).mean());row['visible_points_worsened_fraction']=float(np.mean(dist-base_dist>max(.1,.02*pred['B_radius_mm'])))
  rows.append(row)
 mm=read_json(ROOT/'outputs/mm/status.json');metrics={'sample':ROOT.name,'status':pred['status'],'primary_candidate':None,'global_assembly_error_mm':None,'GT_wall_count':gt['wall_count'],'GT_diameter_mm':gt['diameter_mm'],'B_diameter_mm':2*pred['B_radius_mm'],'generated_topology':pred['geometry'],'MM_visible_pixel_MAE':mm['visible_pixel_MAE'],'scale_observation_IoU':fit['best']['dense_IoU_768'],'scale_relative_spread':fit['relative_scale_spread'],'visible_surface_alignment':alignment,'candidate_metrics':rows,'interpretation':'all candidates listed; no GT-based winner, rescaling or feedback to prediction; null interface errors if visible-only alignment ambiguous','source_frozen_sha256':digest(out/'frozen_prediction.json')}
 rep=ROOT/'reports';save_json(rep/'metrics.json',metrics)
 if rows:
  with (rep/'candidate_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 else:(rep/'candidate_metrics.csv').write_text('candidate,status\n,no_supported_candidate\n')
 panels=[('Observed A',Image.open(ROOT/'inputs/A_occluded.png')),('MM completion',Image.open(ROOT/'outputs/mm/A_completed.png'))]
 rgb=render(m.vertices@R.T+t,m.faces,cam)[0];Image.fromarray(rgb).save(rep/'scoring_alignment.png');panels.append(('Generated / silhouette fit; side unresolved',Image.open(ROOT/'reports/scale_then_axis_v1/observation/best_observation.png')))
 if pred['edited_candidates']:
  for cid in pred['edited_candidates'][:2]:
   y=np.load(out/(cid+'.npz'));panels.append((cid+' / hypothesis',Image.fromarray(render(y['vertices']@R.T+t,y['faces'],cam)[0])))
 panels.append(('GT A / scoring only',Image.open(ROOT/'scoring_only/A_complete.png')))
 sheet=Image.new('RGB',(512*len(panels),550),'white');draw=ImageDraw.Draw(sheet)
 for i,(title,im) in enumerate(panels):sheet.paste(im.convert('RGB').resize((512,512)),(512*i,32));draw.text((512*i+6,8),title,fill='black')
 sheet.save(rep/'comparison.jpg',quality=92)
 for name,h in frozen['files'].items():assert digest(out/name)==h
 save_json(rep/'scoring_complete.json',{'prediction_hashes_unchanged':True,'no_prediction_feedback':True,'visible_only_rigid_scoring':True,'scale_not_refitted':True});print(json.dumps({k:metrics[k] for k in ['sample','status','MM_visible_pixel_MAE','scale_observation_IoU']}),flush=True)
if __name__=='__main__':main()
