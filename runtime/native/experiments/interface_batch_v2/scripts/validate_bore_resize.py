"""Independent observation-space validation, never feeds pose back to editing."""
from common import *
from geometry import render
from roi_tracking import point_gate
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh,gc

def main():
 isolate_prediction()
 out=ROOT/'outputs/regional_bore_resize_v3';rep=ROOT/'reports/regional_bore_resize_v3';rep.mkdir(exist_ok=True)
 frozen=read_json(out/'frozen_prediction.json')
 for n,h in frozen['files'].items():assert digest(out/n)==h
 pred=read_json(out/'prediction.json');exports={r['id']:r for r in read_json(out/'portable_exports.json')['records']};transfer=read_json(ROOT/'outputs/roi_surface_v1/geometry_transfer.json')
 src=np.load(transfer['source_mesh']);v=src['vertices']*transfer['scale_mm_per_model_unit'];f=src['faces'];mask=Image.open(ROOT/'inputs/occluder_mask.png').convert('L');outside=np.array(mask)==0
 rows=[];panels=[]
 for row in pred['rows']:
  hid=row['id'];p=read_json(ROOT/'outputs/roi_surface_v1'/hid/'observation_only.json');R=np.array(p['R']);center=np.array(p['center_native'])*p['scale']
  def observe(verts):
   q=(verts-center)@R.T;q[:,:2]+=p['xy_mm'];return q
  def project(q):return np.column_stack([q[:,0]/p['span_mm']*p['resolution']+p['resolution']/2,p['resolution']/2-q[:,1]/p['span_mm']*p['resolution']])
  changes={}
  for kind in ['added','removed']:
   d=np.load(out/hid/(kind+'_material_mm.npz'));uv=project(observe(d['vertices']));inside=point_gate(uv,mask)
   changes[kind]={'vertices':len(inside),'outside_ROI_vertices':int((~inside).sum()),'pixel_bounds':[uv.min(0).tolist(),uv.max(0).tolist()]}
  g=trimesh.load(exports[hid]['path'],force='mesh',process=False);vv=g.vertices*1000;ff=g.faces
  cam={'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':p['span_mm'],'resolution':p['resolution']}
  rgb0,ids0,z0=render(observe(v),f,cam);rgb1,ids1,z1=render(observe(vv),ff,cam)
  both=outside&(ids0>=0)&(ids1>=0);depthdiff=np.abs(z1[both]-z0[both]);silchange=int(np.sum(outside&((ids0>=0)!=(ids1>=0))))
  bounds=float(np.max(np.abs(np.stack([vv.min(0),vv.max(0)]) - np.stack([v.min(0),v.max(0)]))))
  result={'id':hid,'changes':changes,'outside_ROI_silhouette_changed_pixels':silchange,'outside_ROI_max_depth_change_mm':float(depthdiff.max()),'outside_ROI_depth_changed_pixels_over_0_001mm':int((depthdiff>.001).sum()),'body_bounds_max_change_mm':bounds,'mesh_zero_area_faces':row['zero_area_faces'],'GLB_zero_area_faces':exports[hid]['zero_area_faces']}
  result['passed']=all(t['outside_ROI_vertices']==0 for t in changes.values()) and silchange==0 and depthdiff.max()<.001 and bounds<1e-4 and row['zero_area_faces']==0 and exports[hid]['zero_area_faces']==0
  rows.append(result)
  panel=Image.new('RGB',(1100,615),'white');draw=ImageDraw.Draw(panel);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
  draw.text((15,8),hid+' | local additive resize | B diameter 6.000 mm',fill='black',font=font)
  for i,rgb in enumerate([rgb0,rgb1]):
   im=Image.fromarray(rgb);panel.paste(im.resize((380,380)),(i*550,45));crop=im.crop((193,156,317,274)).resize((248,236));panel.paste(crop,(i*550+280,340))
   text=('Before: %.3f mm'%(2*row['before']['median_radius_mm'])) if i==0 else ('After: %.3f mm'%(2*row['after']['median_radius_mm']))
   draw.text((i*550+15,590),text,fill='black',font=font)
  panel.save(rep/(hid+'.png'));panels.append(panel);print('VALIDATION',json.dumps(result),flush=True)
  del vv,ff,rgb0,rgb1,ids0,ids1,z0,z1;gc.collect()
 canvas=Image.new('RGB',(1100,1230),'white')
 for i,im in enumerate(panels):canvas.paste(im,(0,615*i))
 canvas.save(rep/'comparison.jpg',quality=93)
 save_json(rep/'validation.json',{'passed':all(r['passed'] for r in rows),'records':rows,'GT_used':False,'observation_pose_used_only_for_validation':True,'prediction_frozen_sha256':digest(out/'frozen_prediction.json')})
 assert all(r['passed'] for r in rows)
if __name__=='__main__':main()
