from common import *
import numpy as np
from PIL import Image,ImageDraw

def main():
 isolate_prediction(block_b=True)
 out=ROOT/'reports/hole_mask_projection_v1';out.mkdir(exist_ok=False)
 fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');cam=read_json(ROOT/'inputs/camera.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];cs=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];mask=np.asarray(Image.open(ROOT/'inputs/occluder_mask.png'))>0;n=cam['resolution'];span=cam['span_mm'];center=np.array(fit['raw_center_for_observation_only']);records=[]
 near=[p for p in fit['candidates'] if p['dense_IoU_768']>=fit['best']['dense_IoU_768']-fit['near_best_IoU_tolerance']]
 sheet=Image.new('RGB',(n*len(near),n+40),'white');title=ImageDraw.Draw(sheet)
 for j,p in enumerate(near):
  R=np.array(p['observation_rotation_local_to_camera']);scale=p['scale_mm_per_model_unit'];xy=np.array(p['observation_xy_mm']);im=Image.open(ROOT/'inputs/A_occluded.png').convert('RGB');overlay=np.asarray(im).copy();overlay[mask]=(overlay[mask]*.55+np.array([255,60,60])*.45).astype(np.uint8);im=Image.fromarray(overlay);draw=ImageDraw.Draw(im);rows=[]
  for i,c in enumerate(cs):
   axis=np.array(c['axis']);lo=c['wall_intervals_mm'][0][0];hi=c['wall_intervals_mm'][-1][1];pts=np.array(c['origin_mm'])[None]+np.array([lo,hi])[:,None]*axis
   q=(pts/s-center)@R.T*scale;q[:,:2]+=xy
   pixels=np.column_stack([q[:,0]/span*n+n/2,n/2-q[:,1]/span*n]);inside=[]
   for k,(x,y) in enumerate(pixels):
    inside.append(bool(0<=x<n and 0<=y<n and mask[int(y),int(x)]));color=(255,30,0) if inside[-1] else (0,180,50);draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=3);draw.text((x+8,y-8),str(i+1),fill=color)
   rows.append({'candidate_id':i+1,'wall_endpoints_pixels':pixels.tolist(),'endpoint_in_occluder_mask':inside,'any_endpoint_in_mask':any(inside)})
  records.append({'pose_start':p['start'],'visible_IoU':p['dense_IoU_768'],'candidate_projections':rows,'overlapping_ids':[r['candidate_id'] for r in rows if r['any_endpoint_in_mask']]});sheet.paste(im,(j*n,40));title.text((j*n+12,12),f"Observation fit {p['start']} / IoU {p['dense_IoU_768']:.4f}",fill='black')
 sheet.save(out/'projection.jpg',quality=92)
 save_json(out/'projection.json',{'type':'preliminary_endpoint_projection_only','source_candidates':'reports/remesh_v1/candidates.json; channels verified on final repaired mesh','mask':'inputs/occluder_mask.png','observation_pose_for_2D_correspondence_only':True,'assembly_pose_used_or_determined':False,'GT_B_used':False,'limitation':'not a final localization; no depth visibility or complete rim overlap test; near-best observation ambiguity retained','poses':records})
 print(json.dumps([{'pose':r['pose_start'],'IoU':r['visible_IoU'],'mask_overlapping_holes':r['overlapping_ids']} for r in records]))
if __name__=='__main__':main()
