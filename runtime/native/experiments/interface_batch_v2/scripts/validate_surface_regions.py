from common import *
from roi_tracking import point_gate
from PIL import Image
import numpy as np

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/roi_surface_v1';frozen=read_json(out/'frozen_regions.json')
 for p,h in frozen['files'].items():assert digest(out/p)==h
 info=read_json(out/'regions.json');src=Path(info['source_mesh']);assert digest(src)==info['source_mesh_sha256'];x=np.load(src);v=x['vertices'];f=x['faces'];mask=Image.open(ROOT/'inputs/occluder_mask.png');rows=[]
 for r in info['records']:
  sub=out/r['id'];data=np.load(sub/'face_regions.npz');ids=data['support_face_ids'];front=data['front_visible_face_ids'];p=read_json(sub/'observation_only.json');R=np.array(p['R']);center=np.array(p['center_native']);q=(v[f[ids]].mean(1)-center)@R.T*p['scale'];q[:,:2]+=p['xy_mm'];uv=np.column_stack([q[:,0]/p['span_mm']*p['resolution']+p['resolution']/2,p['resolution']/2-q[:,1]/p['span_mm']*p['resolution']]);inside=point_gate(uv,mask);allowed_border=np.isin(ids,front);assert np.all(inside|allowed_border);assert len(np.unique(ids))==len(ids) and np.isin(front,ids).all();rows.append({'id':r['id'],'support_faces':len(ids),'outside_centroid_but_visible_pixel_overlaps_ROI':int((~inside&allowed_border).sum()),'all_region_faces_accounted_for_by_ROI':True,'observation_consistency_passed':r['status']=='observation_consistent_region_hypothesis'})
 transfer=read_json(out/'geometry_transfer.json');assert not transfer['contains_camera_or_observation_pose'];assert transfer['source_mesh_sha256']==digest(src)
 for r in transfer['regions']:assert digest(Path(r['faces_file']))==r['faces_sha256']
 save_json(out/'frozen_transfer.json',{'files':{'geometry_transfer.json':digest(out/'geometry_transfer.json')},'frozen_regions_sha256':digest(out/'frozen_regions.json')})
 for p,h in read_json(ROOT/'reports/frozen_inputs.json').items():
  if not p.startswith('B_'):assert digest(ROOT/'inputs'/p)==h
 for p,h in read_json(ROOT/'outputs/interfaces/frozen_prediction.json')['files'].items():assert digest(ROOT/'outputs/interfaces'/p)==h
 result={'passed':True,'records':rows,'observation_pose_not_in_geometry_transfer':True,'source_mesh_and_legacy_A_inputs_predictions_unchanged':True,'tracking_manifest_unchanged':digest(ROOT/'outputs/roi_tracking_v1/manifest.json')==info['tracking_manifest_sha256'],'GT_B_used':False,'conditional_correspondence_only':True};assert result['tracking_manifest_unchanged'];save_json(ROOT/'reports/roi_surface_v1/validation.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
