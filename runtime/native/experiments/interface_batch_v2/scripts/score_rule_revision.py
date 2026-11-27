"""Independent visible-surface rigid scoring of frozen candidates. No feedback to prediction."""
from common import *
from geometry import render,unit
from score import rigid
from scipy.ndimage import binary_erosion,sobel
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image
import numpy as np

def main():
 out=ROOT/'outputs/rule_revision_v1';rep=ROOT/'reports/rule_revision_v1';frozen=read_json(out/'frozen_prediction.json')
 for name,h in frozen['files'].items():assert digest(out/name)==h
 pred=read_json(out/'prediction.json');rows=[];alignment=None
 if pred['candidates']:
  tf=read_json(out/'geometry_transfer_missing.json');s=tf['scale_mm_per_model_unit'];x=np.load(tf['source_mesh']);v=x['vertices']*s;faces=x['faces'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');center=np.array(fit['raw_center_for_observation_only'])*s;span=read_json(ROOT/'inputs/camera.json')['span_mm'];poses={p['id']:p for p in read_json(ROOT/'outputs/correspondence/observation_only.json')['records']};groups=read_json(out/'local_correspondence.json')['axis_groups'];mask=np.array(Image.open(ROOT/'inputs/occluder_mask.png'))>0
  pts=np.load(ROOT/'scoring_only/visible_points.npz');pix=pts['pixels_xy'];vis=np.array(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;im=np.array(Image.open(ROOT/'inputs/A_occluded.png').convert('RGB'),float).mean(2);flat=np.hypot(sobel(im,0)/8,sobel(im,1)/8)<3;allowed=binary_erosion(vis,iterations=5)&flat;use=allowed[pix[:,1],pix[:,0]];target=pts['points'][use];target=target[np.linspace(0,len(target)-1,min(5000,len(target))).astype(int)];cam=read_json(ROOT/'scoring_only/camera.json');C=np.array(cam['frame']);solutions=[]
  for g in groups:
   for h in g['local_observation_hypotheses']:
    pose=poses[h['pose']];Q=np.array(pose['R']);xy=np.array(h['local_observation_xy_mm']);q=(v-center)@Q.T;q[:,:2]+=xy;_,ids,_=render(q,faces,{'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':768});kept=np.unique(ids[(ids>=0)&allowed]);points=v[np.unique(faces[kept])];tree=cKDTree(points);R=C@Q;t=np.array(cam['center_mm'])+C@np.r_[xy,0]-R@center
    for _ in range(35):
     dist,ind=tree.query((target-t)@R,workers=4);ok=dist<=np.quantile(dist,.9);Rnew,tnew=rigid(points[ind[ok]],target[ok]);change=np.linalg.norm(Rnew-R)+np.linalg.norm(tnew-t);R,t=Rnew,tnew
     if change<1e-5:break
    dist,_=tree.query((target-t)@R,workers=4);solutions.append({'axis_group':g['id'],'pose':h['pose'],'R':R.tolist(),'t':t.tolist(),'median_mm':float(np.median(dist)),'p95_mm':float(np.percentile(dist,95)),'trimmed_rmse_mm':float(np.sqrt(np.mean(np.sort(dist)[:int(len(dist)*.9)]**2))),'fixed_source_visible_vertices':len(points)})
  solutions.sort(key=lambda z:z['trimmed_rmse_mm']);best=solutions[0];near=[z for z in solutions if z['trimmed_rmse_mm']<=best['trimmed_rmse_mm']*1.05+1e-6];ambiguous=any(Rotation.from_matrix(np.array(z['R'])@np.array(best['R']).T).magnitude()>np.radians(5) for z in near[1:]);reliable=bool(not ambiguous and best['p95_mm']<.03*np.linalg.norm(np.ptp(v,axis=0)));alignment={'best':best,'candidates':solutions,'ambiguous':ambiguous,'reliable_for_diagnostic_metrics':reliable,'target_points':len(target),'scale_frozen':True,'GT_and_prediction_visible_surfaces_only':True,'no_hidden_hole_wall_in_alignment':True};save_json(rep/'visible_alignment.json',alignment)
 gt=read_json(ROOT/'scoring_only/ground_truth.json')
 for c in pred['candidates']:
  row={'id':c['id'],'GT_diameter_mm':gt['diameter_mm'],'after_diameter_mm':2*c['checks']['bore_checks'][0]['median_radius_mm'] if 'checks' in c else None,'axis_error_deg':None,'local_axis_offset_mm':None,'global_assembly_error_mm':None,'geometry_candidate_only':True,'GT_used_for_selection':False}
  if row['after_diameter_mm'] is not None:row['diameter_error_mm']=abs(row['after_diameter_mm']-gt['diameter_mm'])
  if alignment and alignment['reliable_for_diagnostic_metrics']:
   R=np.array(alignment['best']['R']);t=np.array(alignment['best']['t']);a=unit(R@np.array(c['support']['axis']));o=R@np.array(c['support']['origin_mm'])+t;ga=unit(gt['hole_axis']);gc=np.mean(gt['mouths_mm'],axis=0);row['axis_error_deg']=float(np.degrees(np.arccos(np.clip(abs(a@ga),0,1))));row['local_axis_offset_mm']=float(np.linalg.norm(np.cross(o-gc,ga)))
  rows.append(row)
 save_json(rep/'score.json',{'rows':rows,'GT_diameter_mm':gt['diameter_mm'],'visible_alignment_reliable':alignment['reliable_for_diagnostic_metrics'] if alignment else None,'prediction_frozen_sha256':digest(out/'frozen_prediction.json'),'no_prediction_feedback':True,'global_assembly_error_mm':None})
 for name,h in frozen['files'].items():assert digest(out/name)==h
 print(json.dumps({'case':ROOT.name,'rows':rows,'alignment_reliable':alignment['reliable_for_diagnostic_metrics'] if alignment else None},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
