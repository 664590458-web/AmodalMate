"""Validate frozen missing-bore edits in the original ROI; observation pose never sets assembly pose."""
from common import *
from geometry import render
from roi_tracking import point_gate
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/rule_revision_v1';rep=ROOT/'reports/rule_revision_v1';rep.mkdir(exist_ok=True)
 for name,h in read_json(out/'frozen_prediction.json')['files'].items():assert digest(out/name)==h
 pred=read_json(out/'prediction.json');corr=read_json(out/'local_correspondence.json');groups={g['id']:g for g in corr['axis_groups']};obs=read_json(ROOT/'outputs/correspondence/observation_only.json');poses={p['id']:p for p in obs['records']};tf=read_json(out/'geometry_transfer_missing.json');scale=tf['scale_mm_per_model_unit'];x=np.load(tf['source_mesh']);v=x['vertices']*scale;f=x['faces'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');center=np.array(fit['raw_center_for_observation_only'])*scale;span=read_json(ROOT/'inputs/camera.json')['span_mm'];mask=Image.open(ROOT/'inputs/occluder_mask.png');outside=np.array(mask)==0;records=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 for c in pred['candidates']:
  if not c['status'].startswith('drilled'):continue
  sub=out/c['id'];edited=np.load(sub/'mesh_mm.npz');removed=np.load(sub/'removed_mm.npz');checks=[]
  for j,h in enumerate(groups[c['id']]['local_observation_hypotheses']):
   p=poses[h['pose']];R=np.array(p['R']);xy=np.array(h['local_observation_xy_mm'])
   def observe(vertices):
    q=(vertices-center)@R.T;q[:,:2]+=xy;return q
   qq=observe(removed['vertices']);uv=np.column_stack([384+qq[:,0]*768/span,384-qq[:,1]*768/span]);outcount=int((~point_gate(uv,mask)).sum());cam={'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':768};im0,id0,z0=render(observe(v),f,cam);im1,id1,z1=render(observe(edited['vertices']),edited['faces'],cam);both=outside&(id0>=0)&(id1>=0);sil=int((outside&((id0>=0)!=(id1>=0))).sum());changeddepth=int((abs(z0[both]-z1[both])>.001).sum());passed=outcount==0 and sil==0 and changeddepth==0
   check={'observation_pose':h['pose'],'image_landmark':h['image_candidate'],'local_xy_mm':xy.tolist(),'changed_vertices_outside_original_ROI':outcount,'outside_silhouette_changed_pixels':sil,'outside_depth_changed_pixels':changeddepth,'passed':passed};checks.append(check);print('SPATIAL',j,check,flush=True)
   if j==0 or passed:
    sheet=Image.new('RGB',(1536,820),'white');d=ImageDraw.Draw(sheet)
    for k,(label,img) in enumerate([('Before: generated mesh',im0),('After: conditional missing-hole edit',im1)]):sheet.paste(Image.fromarray(img),(k*768,45));d.text((k*768+15,12),label,font=font,fill='black')
    yy,xx=np.where(~outside)
    for k in [0,1]:d.rectangle((k*768+int(xx.min()),45+int(yy.min()),k*768+int(xx.max()),45+int(yy.max())),outline='#e39727',width=2)
    sheet.save(rep/(c['id']+'_edit_comparison.jpg'),quality=94)
  records.append({'id':c['id'],'local_spatial_accepted':any(c['passed'] for c in checks),'checks':checks,'whole_object_appearance_passed':False,'concentricity_assumption':True,'assembly_solved':False})
 save_json(rep/'spatial_validation.json',{'records':records,'GT_used':False,'criterion':'all removed vertices project inside original ROI; outside silhouette/depth unchanged','not_whole_object_reconstruction_validation':True});print('DONE',flush=True)
if __name__=='__main__':main()
