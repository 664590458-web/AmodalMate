from common import *
from geometry import unit,basis,render
from scipy.ndimage import label
from trimesh.ray.ray_pyembree import RayMeshIntersector
import numpy as np,trimesh
from PIL import Image,ImageDraw

def load(path):
 x=np.load(path);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/solid_repair_final';rep=ROOT/'reports/solid_repair_final';rep.mkdir(exist_ok=False);frozen=read_json(out/'frozen_repair.json')
 for name,h in frozen['files'].items():assert digest(out/name)==h
 before=load(ROOT/'outputs/official_geometry_standard/G4/raw.npz');after=load(out/'raw.npz');shell=load(ROOT/'outputs/topology_repair_v2/raw.npz');rinfo=read_json(out/'repair.json');s=rinfo['fixed_scale_mm_per_model_unit'];bounds=before.bounds;span=np.linalg.norm(before.extents)
 ray0=RayMeshIntersector(before);ray1=RayMeshIntersector(after);rayshell=RayMeshIntersector(shell)
 # Criteria fixed before evaluation: all explicit clear hole rays preserved; each silhouette IoU >=.98.
 criteria={'min_projection_IoU':.98,'explicit_hole_newly_blocked_max':0,'grid_corridor_changes':'record and visually inspect; no exact zero-change assumption for voxel repair'}
 origins=[];directions=[];axischecks=[]
 for axis in range(3):
  other=[i for i in range(3) if i!=axis];grid=[np.linspace(bounds[0,i],bounds[1,i],66)[1:-1] for i in other];u,v=np.meshgrid(*grid);pts=np.zeros((u.size,3));pts[:,other[0]]=u.ravel();pts[:,other[1]]=v.ravel();pts[:,axis]=bounds[0,axis]-span;direction=np.zeros_like(pts);direction[:,axis]=1;origins.extend(pts);directions.extend(direction)
  a=ray0.intersects_any(pts,direction);b=ray1.intersects_any(pts,direction);colors=np.full((4096,3),245,np.uint8);colors[a&b]=[110,110,110];colors[~a&b]=[230,40,40];colors[a&~b]=[40,80,230];Image.fromarray(colors.reshape(64,64,3)).resize((512,512),Image.Resampling.NEAREST).save(rep/f'corridors_axis{axis}.png');axischecks.append({'axis':axis,'rays':4096,'open_before':int((~a).sum()),'newly_blocked':int((~a&b).sum()),'newly_open':int((a&~b).sum())})
 prior=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];probe=[]
 for i,c in enumerate(prior):
  axis=unit(c['axis']);P=basis(axis);center=np.array(c['origin_mm'])/s;r=c['fitted_radius_mm']/s;z=(before.vertices-center)@axis;theta=np.arange(16)*2*np.pi/16;offsets=np.vstack([np.zeros((1,3)),.5*r*(np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1])]);start=center+axis*(z.min()-span)+offsets;dirs=np.broadcast_to(axis,start.shape);a=ray0.intersects_any(start,dirs);b=ray1.intersects_any(start,dirs);probe.append({'candidate':i,'rays':len(start),'clear_before':int((~a).sum()),'clear_after':int((~b).sum()),'newly_blocked':int((~a&b).sum())})
 views=[[.12,1,.15],[1,.15,.12],[.15,.12,1],[1,1,1],[-1,1,1],[1,-1,1]];sheet=Image.new('RGB',(768,len(views)*420),'white');draw=ImageDraw.Draw(sheet);projections=[]
 for i,d in enumerate(views):
  toward=unit(d);right=unit(np.cross([0,0,1],toward));up=np.cross(toward,right);cam={'frame':np.column_stack([right,up,toward]).tolist(),'center_mm':bounds.mean(0).tolist(),'span_mm':span*1.1,'resolution':384};rgb0,ids0,_=render(before.vertices,before.faces,cam);rgb1,ids1,_=render(after.vertices,after.faces,cam);a=ids0>=0;b=ids1>=0;projections.append({'view':d,'IoU':float((a&b).sum()/max((a|b).sum(),1)),'new_foreground_pixels':int((~a&b).sum()),'lost_foreground_pixels':int((a&~b).sum())})
  for j,(title,img) in enumerate([('Generated geometry / before repair',rgb0),('Solid repair / same camera',rgb1)]):sheet.paste(Image.fromarray(img),(j*384,i*420+28));draw.text((j*384+6,i*420+7),title,fill='black')
 sheet.save(rep/'comparison.jpg',quality=92)
 central=[]
 for axis in range(3):
  p=bounds.mean(0);p[axis]=bounds[0,axis]-span;d=np.eye(3)[axis];entry={'axis':axis}
  for key,ray in [('original',ray0),('official_shell',rayshell),('solid_repair',ray1)]:
   hit,_,_=ray.intersects_location(p[None],d[None],multiple_hits=True);entry[key+'_intersections_mm']=np.sort(hit[:,axis]*s).tolist()
  central.append(entry)
 accepted=min(p['IoU'] for p in projections)>=criteria['min_projection_IoU'] and all(p['newly_blocked']==0 for p in probe)
 result={'status':'checks_passed_pending_visual_review' if accepted else 'shape_or_channel_check_failed','criteria':criteria,'repair':rinfo,'corridor_checks':axischecks,'hole_corridors':probe,'projection_checks':projections,'central_material_rays':central,'GT_B_or_image_pose_used':False,'target_interface_identified':False,'new_assembly_claim':False,'limitations':'finite probes and views; no GT shape restoration claim'}
 for name,h in frozen['files'].items():assert digest(out/name)==h
 save_json(rep/'validation.json',result);print(ROOT.name,json.dumps({k:result[k] for k in ['status','corridor_checks','hole_corridors','projection_checks','central_material_rays']}),flush=True)
if __name__=='__main__':main()
