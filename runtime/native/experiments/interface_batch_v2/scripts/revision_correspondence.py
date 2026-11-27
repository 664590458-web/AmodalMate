"""Local structural correspondence for the new missing-hole branch; keep global failures visible."""
from common import *
from geometry import unit,basis
from PIL import Image
import numpy as np

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/rule_revision_v1';land=read_json(out/'image_landmarks.json')['candidates'];geom=read_json(out/'geometry_landmarks.json')['rows'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];span=read_json(ROOT/'inputs/camera.json')['span_mm'];obs=read_json(ROOT/'outputs/correspondence/observation_only.json');poses={p['id']:p for p in obs['records']};occ=np.array(Image.open(ROOT/'inputs/occluder_mask.png'))>0;center=np.array(fit['raw_center_for_observation_only'])*s;records=[]
 for row in geom:
  h=land[row['image_candidate']];p=poses[row['observation_pose']];R=np.array(p['R']);xy=np.array(p['xy_mm']);ang=np.radians(h['angle_deg']);T=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]]);hc=np.array(h['center_px']);hr=np.array(h['radii_px'])
  for k,c in enumerate(row['proposed_supports']):
   a=unit(c['axis']);P=basis(a);o=np.array(c['origin_mm']);t=np.arange(128)*2*np.pi/128;points=o+c['outer_radius_mm']*(np.cos(t)[:,None]*P[:,0]+np.sin(t)[:,None]*P[:,1]);qq=(points-center)@R.T;qq[:,:2]+=xy;uv=np.column_stack([384+qq[:,0]*768/span,384-qq[:,1]*768/span]);projected_ring_center=uv.mean(0);shift=hc-projected_ring_center;local_xy=xy+np.array([shift[0],-shift[1]])*span/768;uv+=shift;err=float(np.mean(abs(np.linalg.norm(((uv-hc)@T)/hr,axis=1)-1)));cc=(o-center)@R.T;cc[:2]+=local_xy;cp=np.array([384+cc[0]*768/span,384-cc[1]*768/span]);ix,iy=np.rint(cp).astype(int);inside=bool(0<=ix<768 and 0<=iy<768 and occ[iy,ix]);accepted=bool(inside and err<=.12 and np.linalg.norm(shift)<=min(hr))
   records.append({'image_candidate':row['image_candidate'],'pose':p['id'],'support':c,'ellipse_normalized_mean_error':err,'projected_center_px':cp.tolist(),'center_inside_ROI':inside,'accepted_local_correspondence':accepted,'global_appearance_passed':p['id'] in obs['retained'],'criterion':'input-derived local exterior support, not original whole-object RGB gate','assembly_pose':False,'local_observation_xy_mm':local_xy.tolist(),'local_translation_adjustment_px':shift.tolist(),'local_translation_rule':'align detected external support centers; no metric scale/3D geometry change'})
 # Merge repeat detections of the same local axis, retaining distinct alternatives.
 groups=[]
 for r in sorted([r for r in records if r['accepted_local_correspondence']],key=lambda x:(x['support']['relative_radial_rmse'],x['ellipse_normalized_mean_error'])):
  c=r['support'];a=unit(c['axis']);o=np.array(c['origin_mm']);g=next((g for g in groups if abs(a@unit(g['support']['axis']))>.99 and np.linalg.norm(np.cross(o-np.array(g['support']['origin_mm']),a))<.05*c['outer_radius_mm']),None)
  if g:g['local_observation_hypotheses'].append(r)
  else:groups.append({'id':f'axis_{len(groups):02d}','support':c,'local_observation_hypotheses':[r]})
 save_json(out/'geometry_transfer_missing.json',{'source_mesh':str(ROOT/'outputs/solid_repair_final/raw.npz'),'source_mesh_sha256':digest(ROOT/'outputs/solid_repair_final/raw.npz'),'scale_mm_per_model_unit':s,'axis_groups':[{'id':g['id'],'support':g['support']} for g in groups],'contains_observation_pose':False,'center_rule':'concentric external round support hypothesis; no GT'})
 save_json(out/'local_correspondence.json',{'all_checks':records,'axis_groups':groups,'unique_axis_under_local_rule':len(groups)==1,'concentric_hole_is_assumption':True,'GT_used':False,'whole_object_appearance_status_unchanged':True});print(json.dumps({'case':ROOT.name,'checks':len(records),'accepted_checks':sum(r['accepted_local_correspondence'] for r in records),'groups':[{k:v for k,v in g.items() if k!='local_observation_hypotheses'} for g in groups],'best_error':min([r['ellipse_normalized_mean_error'] for r in records],default=None)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
