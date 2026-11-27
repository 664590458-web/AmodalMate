"""Use only observable pixels to compare saved observation poses; never set assembly pose."""
from common import *
from geometry import render
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label,binary_fill_holes,binary_erosion,binary_dilation,distance_transform_edt,sobel

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/mask_localization_v2';rep=ROOT/'reports/mask_localization_v2';out.mkdir(exist_ok=False);rep.mkdir(exist_ok=False)
 protocol={'purpose':'target-hole correspondence from allowed observed RGB and masks','input_pose_candidates':'all 12 saved observation fits, each rendered at the single frozen scale; expand because silhouette-only filtering confused front/back','fixed_metric_scale':True,'no_pose_transferred_to_assembly':True,'primary_rule':'eligible if visible mask IoU >=.95 and visible hole IoU >=.20; rank by observed-edge distance; prefer one only if best edge distance <=80% of second; all diagnostics retained; heuristic correspondence, not ground-truth certification','hole_components':'enclosed background >=16 pixels, not touching occlusion expanded by3px','notch':'outer boundary includes any visible notch; no manually selected ROI','B_or_GT_used':False}
 save_json(out/'protocol.json',protocol)
 fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');cam=read_json(ROOT/'inputs/camera.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];center=np.array(fit['raw_center_for_observation_only']);occ=np.asarray(Image.open(ROOT/'inputs/occluder_mask.png'))>0;visible=np.asarray(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;rgb=np.asarray(Image.open(ROOT/'inputs/A_occluded.png').convert('RGB'));valid=~binary_dilation(occ,iterations=3);body=binary_fill_holes(visible|occ);labs,num=label(body&~visible&~occ);holes=np.zeros_like(visible)
 for i in range(1,num+1):
  mask=labs==i
  if mask.sum()>=16 and not (binary_dilation(mask,iterations=3)&occ).any():holes|=mask
 outer=(body&~binary_erosion(body))&valid;douter=distance_transform_edt(~outer)
 roi=binary_dilation(body,iterations=8)&valid
 def edges(im):
  gray=np.asarray(im,dtype=float).mean(2);mag=np.hypot(sobel(gray,0)/8,sobel(gray,1)/8);return (mag>=8)&roi
 targetedge=edges(rgb);dedge=distance_transform_edt(~targetedge)
 Image.fromarray(holes.astype(np.uint8)*255).save(rep/'observed_hole_mask.png')
 raw=np.load(ROOT/'outputs/solid_repair_final/raw.npz');v,f=raw['vertices'],raw['faces'];near=fit['candidates'];cs=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];records=[];n=cam['resolution'];displaycam={'frame':np.eye(3).tolist(),'center_mm':[0,0,0],'span_mm':cam['span_mm'],'resolution':n};sheet=Image.new('RGB',(n*3,(n+45)*len(near)),'white');draw=ImageDraw.Draw(sheet)
 for j,p in enumerate(near):
  R=np.array(p['observation_rotation_local_to_camera']);q=(v-center)@R.T*s;q[:,:2]+=p['observation_xy_mm'];im,ids,depth=render(q,f,displaycam);mask=ids>=0;predbody=binary_fill_holes(mask);predholes=predbody&~mask&valid;predouter=(predbody&~binary_erosion(predbody))&valid;edge=edges(im)
  hole_iou=float((holes&predholes).sum()/max((holes|predholes).sum(),1));outerdist=float((douter[predouter].mean()+distance_transform_edt(~predouter)[outer].mean())/2);edgedist=float((dedge[edge].mean()+distance_transform_edt(~edge)[targetedge].mean())/2)
  ids_in_mask=[]
  for ci,c in enumerate(cs):
   ends=np.array(c['origin_mm'])[None]+np.array([c['wall_intervals_mm'][0][0],c['wall_intervals_mm'][-1][1]])[:,None]*np.array(c['axis']);cp=(ends/s-center)@R.T*s;cp[:,:2]+=p['observation_xy_mm'];pix=np.column_stack([cp[:,0]/cam['span_mm']*n+n/2,n/2-cp[:,1]/cam['span_mm']*n]);inside=[bool(0<=x<n and 0<=y<n and occ[int(y),int(x)]) for x,y in pix]
   if any(inside):ids_in_mask.append(ci+1)
  row={'pose_start':p['start'],'visible_hole_IoU':hole_iou,'outer_boundary_mean_distance_px':outerdist,'visible_edge_mean_distance_px':edgedist,'visible_mask_IoU':float((visible&mask&valid).sum()/max(((visible|mask)&valid).sum(),1)),'target_hole_ids':ids_in_mask,'fixed_scale':s,'observation_pose_only':p};records.append(row)
  overlay=rgb.copy();overlay[holes&~predholes]=[240,40,40];overlay[predholes&~holes]=[30,90,240];overlay[holes&predholes]=[30,200,50];overlay[occ]=[240,160,60]
  for k,(title,arr) in enumerate([('Observed / occluded',rgb),(f"Generated pose {p['start']} / holes IoU {hole_iou:.3f}",im),('Hole overlap: green match, red/blue mismatch',overlay)]):sheet.paste(Image.fromarray(arr),(k*n,j*(n+45)+45));draw.text((k*n+10,j*(n+45)+12),title,fill='black')
  Image.fromarray(im).save(rep/f"pose_{p['start']}.png");np.savez_compressed(rep/f"pose_{p['start']}_render.npz",surface=mask,depth=depth)
  print(json.dumps({k:val for k,val in row.items() if k!='observation_pose_only'}),flush=True)
 eligible=[r for r in records if r['visible_mask_IoU']>=.95 and r['visible_hole_IoU']>=.2];eligible.sort(key=lambda x:x['visible_edge_mean_distance_px']);assert eligible;b=eligible[0];unique=len(eligible)==1 or b['visible_edge_mean_distance_px']<=.8*eligible[1]['visible_edge_mean_distance_px']
 ids=b['target_hole_ids'] if unique else sorted({c for r in records for c in r['target_hole_ids']});transfer={'status':'preferred_observable_correspondence' if unique else 'observation_correspondence_ambiguous','primary_candidate_id':ids[0] if unique and len(ids)==1 else None,'retained_candidate_ids':ids,'scale_mm_per_model_unit':s,'candidate_source':'reports/remesh_v1/candidates.json; 1-based IDs','GT_used':False,'assembly_pose_solved':False,'contains_observation_pose':False}
 save_json(out/'diagnostics.json',{'protocol':protocol,'observed_background_hole_components':label(holes)[1],'ranked_poses':sorted(records,key=lambda x:x['visible_edge_mean_distance_px']),'preferred_pose_start':b['pose_start'],'selection_is_heuristic':True,'note':'Hole masks test through-view apertures, not full 3D inner wall; image edges also depend on generated shape and shading.'});save_json(out/'target_transfer.json',transfer);sheet.save(rep/'comparison.jpg',quality=92);save_json(out/'frozen_prediction.json',{'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print('LOCALIZATION',json.dumps(transfer),flush=True)
if __name__=='__main__':main()
