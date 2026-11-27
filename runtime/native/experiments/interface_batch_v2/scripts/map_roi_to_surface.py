"""Project the input-defined ROI onto a frozen mesh using existing observation hypotheses.
No new pose optimization, global hole search, B geometry, or hidden truth.
"""
from common import *
from geometry import render
from roi_tracking import point_gate
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
import numpy as np,trimesh

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/roi_surface_v1';rep=ROOT/'reports/roi_surface_v1';out.mkdir(exist_ok=False);rep.mkdir(exist_ok=False)
 tracking=read_json(ROOT/'outputs/roi_tracking_v1/manifest.json');src=ROOT/'outputs/solid_repair_final/raw.npz';assert digest(src)==tracking['associated_meshes']['outputs/solid_repair_final/raw.npz']['sha256'];mask=Image.open(ROOT/tracking['stages']['observed']['mask']).convert('L');occ=np.asarray(mask)>0;obs=np.asarray(Image.open(ROOT/'inputs/A_occluded.png').convert('RGB'));visible=np.asarray(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;cam=read_json(ROOT/'inputs/camera.json');n=cam['resolution'];span=cam['span_mm'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');center=np.array(fit['raw_center_for_observation_only']);s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
 log=ROOT/'logs/refine_observation_correspondence.log';completed=[]
 for line in log.read_text().splitlines():
  try:r=json.loads(line)
  except ValueError:continue
  if 'normalized_visible_RGB_MAE' in r:completed.append(r)
 assert len(completed)>0;best=min(r['normalized_visible_RGB_MAE'] for r in completed);retained=[r for r in completed if r['normalized_visible_RGB_MAE']<=best+.002];retained.sort(key=lambda r:r['normalized_visible_RGB_MAE'])
 save_json(out/'protocol.json',{'existing_completed_pose_fits':len(completed),'reuse_only':True,'no_new_search':True,'near_best_RGB_loss_tolerance':.002,'source_optimization_was_interrupted':True,'source_log_sha256':digest(log),'criterion':'re-render fixed final mesh: visible mask IoU >= .97 and visible RGB MAE/255 <=.03','region':'input ROI projected along viewing rays; depth-unresolved support region, not true hidden interface label','front_faces':'raster-visible triangle IDs within original mask','support_faces':'triangle centers project inside original mask, union front-visible faces','B_GT_used':False})
 x=np.load(src);v=x['vertices'];f=x['faces'];centers=v[f].mean(1);camera={'frame':np.eye(3).tolist(),'center_mm':[0,0,0],'span_mm':span,'resolution':n};records=[];sheet=Image.new('RGB',(n*3,(n+45)*len(retained)),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 for k,p in enumerate(retained):
  hid=f"hypothesis_{p['start_index']:02d}";sub=out/hid;sub.mkdir();R=np.array(p['R']);xy=np.array(p['xy_mm']);q=(v-center)@R.T*s;q[:,:2]+=xy;im,ids,depth=render(q,f,camera);valid=~occ;pred=ids>=0;area=(visible|pred)&valid;iou=float((visible&pred&valid).sum()/max(area.sum(),1));mae=float(np.abs(im.astype(float)-obs.astype(float))[area].mean()/255);accepted=iou>=.97 and mae<=.03
  pc=(centers-center)@R.T*s;pc[:,:2]+=xy;uv=np.column_stack([pc[:,0]/span*n+n/2,n/2-pc[:,1]/span*n]);support=point_gate(uv,mask);front=np.unique(ids[occ&(ids>=0)]);support[front]=True;support_ids=np.flatnonzero(support);np.savez_compressed(sub/'face_regions.npz',support_face_ids=support_ids,front_visible_face_ids=front)
  # Preserve the full valid mesh; color vertices for viewing only, not to infer exact hole boundaries.
  vertex_color=np.tile([170,182,193,255],(len(v),1)).astype(np.uint8);vertex_color[np.unique(f[support_ids])]=[25,210,115,255];m=trimesh.Trimesh(v*s*.001,f,vertex_colors=vertex_color,process=False);m.export(sub/'A_target_region.glb');loaded=trimesh.load(sub/'A_target_region.glb',force='mesh',process=False);assert len(loaded.faces)==len(f) and loaded.is_volume
  np.savez_compressed(sub/'observation_projection.npz',R=R,xy_mm=xy,center_native=center,scale=s)
  observation_record={'R':R.tolist(),'xy_mm':xy.tolist(),'center_native':center.tolist(),'scale':s,'span_mm':span,'resolution':n};save_json(sub/'observation_only.json',observation_record)
  marked=im.copy();idx=ids>=0;sel=np.zeros_like(idx);sel[idx]=support[ids[idx]];marked[sel]=(marked[sel]*.45+np.array([20,220,110])*.55).astype(np.uint8);observed=obs.copy();observed[occ]=(observed[occ]*.55+np.array([20,220,110])*.45).astype(np.uint8)
  # Extra view is for display only; no fitting or additional observation.
  Q=Rotation.from_euler('xy',[12,-18],degrees=True).as_matrix();oblique=q@Q.T;im2,ids2,_=render(oblique,f,camera);idx=ids2>=0;sel2=np.zeros_like(idx);sel2[idx]=support[ids2[idx]];im2[sel2]=(im2[sel2]*.45+np.array([20,220,110])*.55).astype(np.uint8)
  for j,(title,arr) in enumerate([('Input: fixed target region',observed),(hid+': corresponding model surface',marked),('Same labeled model / alternate display view',im2)]):sheet.paste(Image.fromarray(arr),(j*n,k*(n+45)+45));draw.text((j*n+10,k*(n+45)+12),title,font=font,fill='black')
  Image.fromarray(marked).save(rep/(hid+'_observation.png'));Image.fromarray(im2).save(rep/(hid+'_oblique.png'));Image.fromarray(im).save(rep/(hid+'_plain.png'))
  row={'id':hid,'status':'observation_consistent_region_hypothesis' if accepted else 'rejected_observation_mismatch','source_completed_fit':p,'visible_IoU':iou,'visible_RGB_MAE_normalized':mae,'front_visible_face_count':len(front),'support_face_count':len(support_ids),'region_pixel_coverage_by_surface':float((occ&pred).sum()/occ.sum()),'faces_file':str(sub/'face_regions.npz'),'display_model':str(sub/'A_target_region.glb'),'GLB_units':'metres','source_mesh_sha256':digest(src),'conditional_on_observation_hypothesis':True,'assembly_pose_known':False};records.append(row);print(json.dumps({k:row[k] for k in ['id','status','visible_IoU','support_face_count']}),flush=True)
 result={'status':'conditional_surface_regions_available','roi_id':tracking['roi_id'],'source_mesh':str(src),'source_mesh_sha256':digest(src),'tracking_manifest_sha256':digest(ROOT/'outputs/roi_tracking_v1/manifest.json'),'scale_mm_per_model_unit':s,'records':records,'unique_correspondence_proven':False,'no_new_observation_search':True,'no_GT_B_used':True,'no_global_hole_search':True,'no_new_inference':True};save_json(out/'regions.json',result);sheet.save(rep/'comparison.jpg',quality=92);save_json(out/'frozen_regions.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}})
 # Pose-free transfer into regional geometry checks. It contains only fixed-mesh face IDs and scale.
 save_json(out/'geometry_transfer.json',{'roi_id':tracking['roi_id'],'source_mesh':str(src),'source_mesh_sha256':digest(src),'scale_mm_per_model_unit':s,'unique_correspondence_proven':False,'regions':[{'id':r['id'],'faces_file':r['faces_file'],'faces_sha256':digest(Path(r['faces_file'])),'conditional_on_observation_hypothesis':True} for r in records if r['status']=='observation_consistent_region_hypothesis'],'contains_camera_or_observation_pose':False,'assembly_pose_known':False});print('REGIONS_DONE',flush=True)
if __name__=='__main__':main()
