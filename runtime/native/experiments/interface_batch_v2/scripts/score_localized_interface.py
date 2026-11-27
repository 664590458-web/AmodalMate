"""Independent scoring after prediction freeze; no feedback to localization/edit."""
from common import *
from score import align_visible
from geometry import unit
import numpy as np,trimesh
from scipy.ndimage import binary_erosion,sobel
from PIL import Image

def main():
 out=ROOT/'outputs/localized_interface_v1';frozen=read_json(out/'frozen_prediction.json')
 for name,h in frozen['files'].items():assert digest(out/name)==h
 pred=read_json(out/'prediction.json');rep=ROOT/'reports/localized_interface_v1';rep.mkdir(exist_ok=False)
 # Pre-existing visible points only; remove image boundary and sharp-edge pixels to avoid hole-wall-driven registration.
 pts=np.load(ROOT/'scoring_only/visible_points.npz');pix=pts['pixels_xy'];vis=np.asarray(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;im=np.asarray(Image.open(ROOT/'inputs/A_occluded.png').convert('RGB'),dtype=float).mean(2);flat=np.hypot(sobel(im,0)/8,sobel(im,1)/8)<3;use=(binary_erosion(vis,iterations=5)&flat)[pix[:,1],pix[:,0]];target=pts['points'][use]
 assert len(target)>1000
 x=np.load(ROOT/'outputs/solid_repair_final/raw.npz');s=pred['scale_mm_per_model_unit'];mesh=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');loc=read_json(ROOT/'outputs/mask_localization_v3/diagnostics.json');fit['candidates'] += [{'observation_rotation_local_to_camera':r['R'],'observation_xy_mm':r['xy_mm']} for r in loc['ranked_fits']];cam=read_json(ROOT/'scoring_only/camera.json');alignment=align_visible(mesh,target,fit,cam,s);save_json(rep/'visible_alignment.json',alignment)
 # Only now load hidden interface dimensions. No selection or model writes follow.
 gt=read_json(ROOT/'scoring_only/ground_truth.json');rows=[];R=np.array(alignment['best']['R']);t=np.array(alignment['best']['t']);ga=unit(gt['hole_axis']);gc=np.mean(gt['mouths_mm'],axis=0);reliable=alignment['reliable_for_interface_metrics']
 for c in pred['records']:
  row={'candidate_id':c['candidate_id'],'primary':c['primary'],'status':c['status'],'GT_diameter_mm':gt['diameter_mm'],'B_diameter_mm':pred['B_diameter_mm'],'before_median_diameter_mm':2*c['before']['median_radius_mm'],'after_median_diameter_mm':2*c['after']['median_radius_mm'] if 'after' in c else None,'axis_error_deg':None,'local_axis_line_offset_mm':None,'global_assembly_error_mm':None,'visible_only_alignment_reliable':reliable,'GT_used_to_select':False}
  row['before_diameter_error_mm']=abs(row['before_median_diameter_mm']-gt['diameter_mm']);row['after_diameter_error_mm']=abs(row['after_median_diameter_mm']-gt['diameter_mm']) if row['after_median_diameter_mm'] is not None else None
  if reliable:
   a=unit(R@np.array(c['source_candidate']['axis']));o=R@np.array(c['source_candidate']['origin_mm'])+t;delta=o-gc;row['axis_error_deg']=float(np.degrees(np.arccos(np.clip(abs(a@ga),0,1))));row['local_axis_line_offset_mm']=float(np.linalg.norm(delta-ga*(delta@ga)))
  rows.append(row)
 result={'rows':rows,'visible_alignment_reliable':reliable,'visible_alignment_ambiguous':alignment['ambiguous'],'visible_points_count':len(target),'registration':'rigid only, fixed image-derived scale, observed flat interior pixels outside occluder; not hidden hole walls','GT_wall_count':gt['wall_count'],'GT_diameter_mm':gt['diameter_mm'],'global_assembly_error_mm':None,'diameter_metric_scope':'diagnostic per retained candidate; correspondence not verified by GT; small voxel-scale differences are not meaningful recovery','prediction_sha256':digest(out/'frozen_prediction.json'),'no_prediction_feedback':True};save_json(rep/'metrics.json',result)
 for name,h in frozen['files'].items():assert digest(out/name)==h
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
