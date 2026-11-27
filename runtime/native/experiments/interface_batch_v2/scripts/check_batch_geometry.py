from common import *
from geometry import render,unit
from interfaces import topology
from PIL import Image,ImageDraw
from trimesh.ray.ray_pyembree import RayMeshIntersector
import numpy as np,trimesh

def main():
 isolate_prediction(block_b=True);rep=ROOT/'reports/geometry_check';rep.mkdir(exist_ok=True)
 def load(p):
  x=np.load(p);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)
 before=load(ROOT/'outputs/official_geometry_standard/G4/raw.npz');after=load(ROOT/'outputs/solid_repair_final/raw.npz');official=load(ROOT/'outputs/official_remesh_v1/raw.npz');top=topology(after);bounds=before.bounds;span=np.linalg.norm(before.extents);views=[[.12,1,.15],[1,.15,.12],[.15,.12,1],[1,1,1],[-1,1,1],[1,-1,1]];rows=[];sheet=Image.new('RGB',(768,420*6),'white');draw=ImageDraw.Draw(sheet)
 for i,d in enumerate(views):
  n=unit(d);u=unit(np.cross([0,0,1],n));v=np.cross(n,u);cam={'frame':np.column_stack([u,v,n]),'center_mm':bounds.mean(0),'span_mm':span*1.1,'resolution':384};im,a,_=render(before.vertices,before.faces,cam);im2,b,_=render(after.vertices,after.faces,cam);a=a>=0;b=b>=0;rows.append({'view':d,'IoU':float((a&b).sum()/max((a|b).sum(),1))})
  sheet.paste(Image.fromarray(im),(0,420*i+30));sheet.paste(Image.fromarray(im2),(384,420*i+30));draw.text((10,420*i+8),'Generated / repaired (same view)',fill='black')
 sheet.save(rep/'comparison.jpg',quality=92)
 # General corridor diagnostic. Specific local-bore rays are checked after ROI localization.
 ray0=RayMeshIntersector(before);ray1=RayMeshIntersector(after);corr=[]
 for axis in range(3):
  other=[i for i in range(3) if i!=axis];gr=[np.linspace(bounds[0,k],bounds[1,k],66)[1:-1] for k in other];u,v=np.meshgrid(*gr);p=np.zeros((u.size,3));p[:,other[0]]=u.ravel();p[:,other[1]]=v.ravel();p[:,axis]=bounds[0,axis]-span;d=np.zeros_like(p);d[:,axis]=1;a=ray0.intersects_any(p,d);b=ray1.intersects_any(p,d);corr.append({'axis':axis,'newly_blocked':int((~a&b).sum()),'newly_open':int((a&~b).sum()),'rays':4096})
 accepted=top['is_volume'] and top['boundary_edges']==0 and top['nonmanifold_edges']==0 and min(r['IoU'] for r in rows)>=.98 and (after.area_faces==0).sum()==0
 info={'accepted_for_local_candidate_checks':bool(accepted),'status':'passed_global_shape_checks_pending_local_corridor' if accepted else 'repair_shape_or_topology_failed','topology':top,'zero_area_faces':int((after.area_faces==0).sum()),'projection_checks':rows,'corridors':corr,'official_remesh_topology':topology(official),'official_remesh_volume_ratio_to_parity':float(abs(official.volume)/after.volume),'GT_B_used':False,'repair_method':'same majority-parity1024 and no-decimation extraction as accepted case002','local_hole_corridor_still_required':True};save_json(rep/'validation.json',info);print(json.dumps(info),flush=True)
if __name__=='__main__':main()
