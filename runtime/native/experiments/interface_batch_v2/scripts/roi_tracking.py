"""Track the observed occlusion ROI through existing MM/TRELLIS preprocessing.

This is coordinate metadata, NOT an extra conditioning input to TRELLIS.
Do not intersect the ROI with predicted alpha: a hole may be background.
"""
from common import ROOT,read_json,save_json,digest,isolate_prediction,trellis_input_crop
from pathlib import Path
import numpy as np
from PIL import Image

VERSION='roi_tracking_v1'

def binary(image):
 return Image.fromarray((np.asarray(image.convert('L'))>=128).astype(np.uint8)*255)

def transform_roi(mask,crop,size):
 """PIL crop convention: left/top inclusive, right/bottom exclusive; edge coords."""
 mask=binary(mask);a=np.asarray(mask)>0;l,t,r,b=map(int,crop);w,h=mask.size
 if not (0<=l<r<=w and 0<=t<b<=h):raise ValueError('Crop must be within the source canvas')
 if a[t:b,l:r].sum()!=a.sum():raise ValueError('Crop discards some target ROI; refusing silent target change')
 sx,sy=size[0]/(r-l),size[1]/(b-t);H=np.array([[sx,0,-l*sx],[0,sy,-t*sy],[0,0,1.]])
 return mask.crop((l,t,r,b)).resize(tuple(size),Image.Resampling.NEAREST),H

def map_points(points,H):
 """Input/output points are pixel-edge coordinates; pixel centers use index+.5."""
 p=np.asarray(points,float);q=np.column_stack([p,np.ones(len(p))])@np.asarray(H).T
 return q[:,:2]/q[:,2:]

def point_gate(points,mask):
 a=np.asarray(binary(mask))>0;p=np.asarray(points,float);inside=(p[:,0]>=0)&(p[:,0]<a.shape[1])&(p[:,1]>=0)&(p[:,1]<a.shape[0]);result=np.zeros(len(p),bool);idx=np.where(inside)[0];xy=np.floor(p[idx]).astype(int);result[idx]=a[xy[:,1],xy[:,0]];return result

def require_surface_correspondence(manifest):
 if manifest['surface_correspondence']['status']!='verified':
  raise RuntimeError('ROI is tracked in image coordinates only. An explicit image-to-mesh correspondence is required before selecting/editing 3D faces; no global-hole fallback.')
 return manifest['surface_correspondence']

def _image(path,image):
 if path.exists():
  old=Image.open(path)
  if old.mode!=image.mode or not np.array_equal(np.asarray(old),np.asarray(image)):raise RuntimeError('Existing ROI artifact differs; create a new version: '+str(path))
 else:image.save(path)

def _load():
 folder=ROOT/'outputs'/VERSION;folder.mkdir(parents=True,exist_ok=True);p=folder/'manifest.json'
 if p.exists():
  doc=read_json(p)
  for rel,h in doc['sources'].items():
   if digest(ROOT/rel)!=h:raise RuntimeError('Frozen ROI source changed: '+rel)
 else:
  doc={'schema':VERSION,'roi_id':ROOT.name+':occluded_interface','definition':'original rectangular occluder mask, NOT hidden hole boundary or predicted object alpha','tracking_kind':'image-coordinate sidecar; not supplied as extra model conditioning','sources':{},'stages':{},'surface_correspondence':{'status':'unresolved','triangle_labels_available':False,'global_hole_search_fallback':False},'GT_B_used':False}
 return folder,doc

def _source(doc,path):
 rel=str(path.relative_to(ROOT));h=digest(path)
 if rel in doc['sources'] and doc['sources'][rel]!=h:raise RuntimeError('Frozen source changed: '+rel)
 doc['sources'][rel]=h

def _stage(folder,doc,key,mask,H,image_ref):
 dest=folder/(key+'_mask.png');_image(dest,mask);a=np.asarray(mask)>0;yy,xx=np.where(a);assert len(xx)>0
 doc['stages'][key]={'mask':str(dest.relative_to(ROOT)),'mask_sha256':digest(dest),'size_wh':list(mask.size),'nonzero_pixels':int(a.sum()),'bbox_xyxy_exclusive':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],'source_to_stage_pixel_edge_transform':np.asarray(H).tolist(),'stage_to_source_pixel_edge_transform':np.linalg.inv(H).tolist(),'image':str(image_ref.relative_to(ROOT)) if image_ref else None,'resampling':'nearest for categorical ROI; image uses existing pipeline resampling','roi_id':doc['roi_id']}

def prepare_observed_roi():
 folder,doc=_load();source=ROOT/'inputs/occluder_mask.png';image=ROOT/'inputs/A_occluded.png';mask=binary(Image.open(source));visible=np.asarray(Image.open(ROOT/'inputs/A_visible_mask.png'))>0
 if mask.size!=Image.open(image).size or visible.shape!=np.asarray(mask).shape:raise ValueError('Observation masks/canvas mismatch')
 if ((np.asarray(mask)>0)&visible).any():raise ValueError('Occluded region overlaps claimed visible pixels')
 for p in [source,image,ROOT/'inputs/A_visible_mask.png',ROOT/'inputs/observation.json']:_source(doc,p)
 _stage(folder,doc,'observed',mask,np.eye(3),image)
 native,H=transform_roi(mask,(0,0,*mask.size),(1024,1024));_stage(folder,doc,'mm_native',native,H,ROOT/'outputs/mm/output_native.png')
 save_json(folder/'manifest.json',doc);return doc

def record_mm_outputs():
 prepare_observed_roi();folder,doc=_load();mask=binary(Image.open(ROOT/'inputs/occluder_mask.png'));completed=ROOT/'outputs/mm/A_completed.png';rgba=ROOT/'outputs/mm/A_completed_rgba.png';native=ROOT/'outputs/mm/output_native.png';edit=ROOT/'outputs/mm/edit_mask.png'
 if Image.open(completed).size!=mask.size or Image.open(rgba).size!=mask.size:raise ValueError('MM output canvas changed; explicit transformation required')
 if Image.open(native).size!=(1024,1024):raise ValueError('Unexpected MM native resolution')
 if not np.array_equal(np.asarray(binary(Image.open(edit))),np.asarray(mask)):raise ValueError('Actual MM edit mask differs from original target ROI')
 for p in [completed,rgba,native,edit]:_source(doc,p)
 _stage(folder,doc,'mm_completed',mask,np.eye(3),completed);doc['checks']={'mm_edit_mask_equals_observed_roi':True,'completed_output_uses_original_canvas':True,'ROI_not_clipped_by_predicted_alpha':True}
 save_json(folder/'manifest.json',doc);return doc

def record_trellis_input(image=None):
 record_mm_outputs();folder,doc=_load();src=ROOT/'outputs/mm/A_completed_rgba.png';crop=trellis_input_crop();rgba=Image.open(src).convert('RGBA').crop(crop);arr=np.asarray(rgba).astype(np.float32)/255;expected=Image.fromarray((arr[:,:,:3]*arr[:,:,3:4]*255).astype(np.uint8));saved=ROOT/'outputs/G4/model_input.png'
 if image is not None and not np.array_equal(np.asarray(image.convert('RGB')),np.asarray(expected)):raise ValueError('Actual TRELLIS input differs from tracked preprocessing')
 if not saved.exists() or not np.array_equal(np.asarray(Image.open(saved).convert('RGB')),np.asarray(expected)):raise ValueError('Saved TRELLIS input differs from reconstructed input')
 _source(doc,saved);mask=binary(Image.open(ROOT/'inputs/occluder_mask.png'));cropped,H=transform_roi(mask,crop,expected.size);_stage(folder,doc,'trellis_crop',cropped,H,saved)
 for n in [512,1024]:
  resized,Hn=transform_roi(mask,crop,(n,n));preview=folder/f'trellis_encoder_{n}_image.png';_image(preview,expected.resize((n,n),Image.Resampling.LANCZOS));_stage(folder,doc,f'trellis_encoder_{n}',resized,Hn,preview)
 alpha=np.asarray(rgba)[:,:,3]>0;roi=np.asarray(cropped)>0;doc['checks'].update({'historical_model_input_pixels_unchanged':True,'target_pixels_outside_predicted_foreground_preserved':int((roi&~alpha).sum()),'crop_keeps_all_source_target_pixels':True});doc['crop_xyxy_exclusive']=crop;doc['coordinate_convention']='pixel edges; a pixel at integer index (x,y) has center (x+.5,y+.5); origin top-left, x right, y down';doc['encoder']='existing DinoV3FeatureExtractor PIL square resize;512 and1024; RGB normalized afterward without geometry change'
 save_json(folder/'manifest.json',doc);return doc

def bind_existing_generation():
 folder,doc=_load();generation=ROOT/'outputs/G4/generation.json';info=read_json(generation);modelinput=ROOT/'outputs/G4/model_input.png'
 assert info['input_sha256']==digest(ROOT/'outputs/mm/A_completed_rgba.png');assert info['model_input_sha256']==digest(modelinput)
 _source(doc,generation);meshes={}
 for rel in ['outputs/G4/raw.npz','outputs/solid_repair_final/raw.npz']:
  p=ROOT/rel
  if p.exists():meshes[rel]={'sha256':digest(p),'roi_id':doc['roi_id'],'region_triangle_ids':None,'image_to_mesh_mapping_status':'unresolved'}
 doc['associated_meshes']=meshes;doc['checks']['generation_input_hashes_unchanged']=True;save_json(folder/'manifest.json',doc);return doc

def main():
 isolate_prediction(block_b=True);record_trellis_input();doc=bind_existing_generation();print(doc['roi_id'],{k:v['size_wh'] for k,v in doc['stages'].items()},doc['checks'])
if __name__=='__main__':main()
