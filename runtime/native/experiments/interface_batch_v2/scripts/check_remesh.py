from common import *
from geometry import unit,render
from interfaces import detect,topology
import numpy as np,trimesh
from scipy.spatial import cKDTree
from scipy.ndimage import label
from PIL import Image,ImageDraw

def mesh(p):
 x=np.load(p);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def edgecheck(p):
 x=np.load(p);f=x['faces'].astype(np.uint32);nv=len(x['vertices']);keys=np.empty(3*len(f),np.uint64)
 for i,(j,k) in enumerate([(0,1),(1,2),(2,0)]):
  a,b=f[:,j],f[:,k];lo=np.minimum(a,b).astype(np.uint64);hi=np.maximum(a,b).astype(np.uint64);keys[i*len(f):(i+1)*len(f)]=(lo<<33)|(hi<<1)|(a>b).astype(np.uint64)
 keys.sort();und=keys>>1;start=np.flatnonzero(np.r_[True,und[1:]!=und[:-1]]);cnt=np.diff(np.r_[start,len(keys)]);ss=start[cnt==2];bad=int((((keys[ss]^keys[ss+1])&1)==0).sum())
 return {'vertices':nv,'faces':len(f),'boundary_edges':int((cnt==1).sum()),'nonmanifold_edges':int((cnt>2).sum()),'same_direction_adjacent_edge_pairs':bad}

def holes(mask):
 labs,n=label(~mask);border=np.unique(np.r_[labs[0],labs[-1],labs[:,0],labs[:,-1]]);counts=np.bincount(labs.ravel());return int(sum(counts[k]>=9 and k not in border for k in range(1,n+1)))

def main():
 isolate_prediction();out=ROOT/'outputs/official_remesh_v1';rep=ROOT/'reports/remesh_v1';rep.mkdir(exist_ok=False);info=read_json(out/'processing.json');source=ROOT/'outputs/G4/raw.npz';assert digest(source)==info['source_sha256']
 old_frozen=read_json(ROOT/'outputs/interfaces/frozen_prediction.json')
 for n,h in old_frozen['files'].items():assert digest(ROOT/'outputs/interfaces'/n)==h
 pre=edgecheck(out/'before_simplification.npz');new=mesh(out/'raw.npz');top=topology(new);top['signed_volume_model_units3']=float(new.volume);top['finite_vertices']=bool(np.isfinite(new.vertices).all());top['degenerate_faces']=int((new.area_faces<1e-16).sum());top['body_count']=int(new.body_count)
 save_json(rep/'topology.json',{'before_simplification':pre,'after_simplification':top});print(ROOT.name,'topology',json.dumps(top),flush=True)
 old=mesh(ROOT/'outputs/official_geometry_standard/G4/raw.npz');oldtop=read_json(ROOT/'outputs/interfaces/prediction.json')['geometry'];s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];rng=np.random.default_rng(42)
 ab=cKDTree(new.vertices).query(old.vertices[rng.choice(len(old.vertices),min(20000,len(old.vertices)),replace=False)],workers=4)[0]*s;ba=cKDTree(old.vertices).query(new.vertices[rng.choice(len(new.vertices),min(20000,len(new.vertices)),replace=False)],workers=4)[0]*s
 dist={'method':'20k sampled vertices in each direction to nearest dense vertex, approximate comparison of two official cleanup branches','median_mm':float(np.median(np.r_[ab,ba])),'p95_mm':float(np.percentile(np.r_[ab,ba],95)),'max_sample_mm':float(max(ab.max(),ba.max()))}
 newmm=new.copy();newmm.apply_scale(s);B=read_json(ROOT/'inputs/B_fit.json');expected=1 if read_json(ROOT/'inputs/observation.json')['interface_class']=='single_wall' else 2
 candidates,_=detect(newmm,B['radius_mm'],expected);save_json(rep/'candidates.json',{'candidates':candidates,'GT_used':False,'primary_candidate':None,'observation_pose_used':False})
 deliver=new.copy();deliver.apply_scale(s*.001);dest=ROOT/'models/A_official_remesh.glb';deliver.export(dest);reload=trimesh.load(dest,force='mesh',process=False);assert np.isfinite(reload.vertices).all() and len(reload.faces)>0;assert np.allclose(reload.extents,deliver.extents,rtol=1e-5,atol=1e-7)
 # Fixed diagnostic views in native coordinates, without GT or fitted observation pose.
 center=(old.bounds[0]+old.bounds[1])/2;span=float(np.linalg.norm(old.extents)*1.1);views=[[1,.15,.12],[.12,1,.15],[.15,.12,1],[1,1,.3],[1,.3,1],[.3,1,1]];sheet=Image.new('RGB',(1152,6*300),'white');draw=ImageDraw.Draw(sheet);projections=[]
 for i,d in enumerate(views):
  toward=unit(d);right=unit(np.cross([0,0,1],toward));up=np.cross(toward,right);C=np.column_stack([right,up,toward]);cam={'frame':C.tolist(),'center_mm':center.tolist(),'span_mm':span,'resolution':384};im0,id0,_=render(old.vertices,old.faces,cam);im1,id1,_=render(new.vertices,new.faces,cam);a=id0>=0;b=id1>=0
  change=np.full_like(im0,255);change[a&b]=[170,180,185];change[a&~b]=[40,100,230];change[b&~a]=[230,70,30]
  row={'view':d,'projection_IoU':float((a&b).sum()/max((a|b).sum(),1)),'background_to_surface_pixels':int((b&~a).sum()),'surface_to_background_pixels':int((a&~b).sum()),'enclosed_background_regions_before':holes(a),'enclosed_background_regions_after':holes(b)};projections.append(row)
  for j,(title,img) in enumerate([('Standard cleanup',im0),('Official remesh',im1),('Red: added / blue: removed',change)]):sheet.paste(Image.fromarray(img).resize((384,272)),(j*384,i*300+28));draw.text((j*384+5,i*300+7),title,fill='black')
 sheet.save(rep/'views.jpg',quality=92)
 result={'case':ROOT.name,'status':'valid_solid_basic_checks' if top['is_volume'] else 'still_invalid_solid','old_topology':oldtop,'remesh_before_simplification':pre,'remesh_final':top,'geometry_difference':dist,'old_candidate_count':len(read_json(ROOT/'outputs/interfaces/prediction.json')['candidates']),'new_candidate_count':len(candidates),'projection_checks':projections,'projection_limit':'fixed-view silhouettes only, not proof of full 3D gap or self-intersection absence','model':str(dest),'GLB_units':'metres','scale_unchanged':True,'GT_used':False,'B_used_to_remesh':False,'prior_outputs_unchanged':True,'model_reload_ok':True,'processing':info}
 save_json(rep/'result.json',result)
 for n,h in old_frozen['files'].items():assert digest(ROOT/'outputs/interfaces'/n)==h
 print(ROOT.name,'CHECK_COMPLETE',result['status'],'candidates',len(candidates),'difference',dist,flush=True)
if __name__=='__main__':main()
