from common import *
from geometry import unit,basis,render
from interfaces import detect
from scipy.spatial import cKDTree
from scipy.ndimage import label
from trimesh.ray.ray_pyembree import RayMeshIntersector
import numpy as np,trimesh
from PIL import Image,ImageDraw

def load(path):
 x=np.load(path);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def hole_count(mask):
 labs,n=label(~mask);border=np.unique(np.r_[labs[0],labs[-1],labs[:,0],labs[:,-1]]);counts=np.bincount(labs.ravel());return int(sum(counts[k]>=9 and k not in border for k in range(1,n+1)))

def main():
 isolate_prediction();out=ROOT/'outputs/topology_repair_v2';rep=ROOT/'reports/topology_repair_v2';rep.mkdir(exist_ok=False);frozen=read_json(out/'frozen_repair.json')
 for name,h in frozen['files'].items():assert digest(out/name)==h
 before=load(ROOT/'outputs/official_remesh_v1/raw.npz');after=load(out/'raw.npz');rinfo=read_json(out/'repair.json');s=rinfo['fixed_scale_mm_per_model_unit'];rng=np.random.default_rng(42)
 distances=[]
 for a,b in [(before,after),(after,before)]:
  points=a.vertices[rng.choice(len(a.vertices),20000,replace=False)];distances.extend(cKDTree(b.vertices).query(points,workers=4)[0]*s)
 distance={'method':'40k bidirectional sampled vertices to dense nearest vertices','p95_mm':float(np.percentile(distances,95)),'max_sample_mm':float(max(distances))}
 # Probe open corridors in three orthogonal directions, with no GT or fitted image pose.
 origins=[];directions=[];bounds=before.bounds;span=np.linalg.norm(before.extents)
 for axis in range(3):
  other=[i for i in range(3) if i!=axis];grid=[np.linspace(bounds[0,i],bounds[1,i],66)[1:-1] for i in other];u,v=np.meshgrid(*grid);pts=np.zeros((u.size,3));pts[:,other[0]]=u.ravel();pts[:,other[1]]=v.ravel();pts[:,axis]=bounds[0,axis]-span;direction=np.zeros_like(pts);direction[:,axis]=1;origins.extend(pts);directions.extend(direction)
 origins=np.asarray(origins);directions=np.asarray(directions);ray0=RayMeshIntersector(before);ray1=RayMeshIntersector(after);a=ray0.intersects_any(origins,directions);b=ray1.intersects_any(origins,directions)
 raychecks={'ray_count':len(origins),'previously_open_paths_newly_blocked':int((~a&b).sum()),'previously_blocked_paths_newly_open':int((a&~b).sum()),'limit':'finite 64x64 grids along 3 native axes; not an exhaustive geometry proof'}
 prior=read_json(ROOT/'reports/remesh_v1/candidates.json')['candidates'];probe=[]
 for i,c in enumerate(prior):
  axis=unit(c['axis']);P=basis(axis);center=np.array(c['origin_mm'])/s;r=c['fitted_radius_mm']/s;z=(before.vertices-center)@axis;theta=np.arange(16)*2*np.pi/16
  offsets=np.vstack([np.zeros((1,3)),.5*r*(np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1])]);start=center+axis*(z.min()-span)+offsets;dirs=np.broadcast_to(axis,start.shape);a=ray0.intersects_any(start,dirs);b=ray1.intersects_any(start,dirs)
  probe.append({'candidate':i,'rays':len(start),'clear_before':int((~a).sum()),'clear_after':int((~b).sum()),'newly_blocked':int((~a&b).sum())})
 fixed=after.copy();fixed.apply_scale(s);B=read_json(ROOT/'inputs/B_fit.json');expected=1 if read_json(ROOT/'inputs/observation.json')['interface_class']=='single_wall' else 2;candidates,_=detect(fixed,B['radius_mm'],expected)
 # Three contrasting views: identical cameras, scales, and light before/after.
 views=[[.12,1,.15],[1,.15,.12],[.15,.12,1]];sheet=Image.new('RGB',(768,3*420),'white');draw=ImageDraw.Draw(sheet);projections=[]
 for i,d in enumerate(views):
  toward=unit(d);right=unit(np.cross([0,0,1],toward));up=np.cross(toward,right);cam={'frame':np.column_stack([right,up,toward]).tolist(),'center_mm':bounds.mean(0).tolist(),'span_mm':span*1.1,'resolution':384};rgb0,ids0,_=render(before.vertices,before.faces,cam);rgb1,ids1,_=render(after.vertices,after.faces,cam);a=ids0>=0;b=ids1>=0;projections.append({'view':d,'IoU':float((a&b).sum()/max((a|b).sum(),1)),'hole_regions_before':hole_count(a),'hole_regions_after':hole_count(b)})
  for j,(title,img) in enumerate([('Official remesh / before repair',rgb0),('Repaired / same camera',rgb1)]):sheet.paste(Image.fromarray(img),(j*384,i*420+28));draw.text((j*384+6,i*420+7),title,fill='black')
 sheet.save(rep/'comparison.jpg',quality=92)
 result={'status':'validated','repair':rinfo,'geometry_difference':distance,'corridor_checks':raychecks,'hole_corridors':probe,'candidate_count_before':len(prior),'candidate_count_after':len(candidates),'candidates_after':candidates,'projection_checks':projections,'GT_used':False,'fixed_scale':True,'target_interface_identified':False,'new_assembly_claim':False}
 assert raychecks['previously_open_paths_newly_blocked']==0;assert all(p['newly_blocked']==0 for p in probe);assert min(p['IoU'] for p in projections)>.999
 for name,h in frozen['files'].items():assert digest(out/name)==h
 save_json(rep/'validation.json',result);print(ROOT.name,'VALIDATED',json.dumps({'rays':raychecks,'difference':distance,'candidates':[len(prior),len(candidates)],'holes':probe}),flush=True)
if __name__=='__main__':main()
