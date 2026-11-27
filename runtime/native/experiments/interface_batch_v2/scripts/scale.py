"""Observe for metric scale only; independently align and edit in A's local frame."""
from common import *
import argparse,itertools
import numpy as np,trimesh
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize,least_squares
from geometry import unit,basis,render,raster

OUT=ROOT/'outputs/scale_then_axis_v1';REP=ROOT/'reports/scale_then_axis_v1';RAW=ROOT/'outputs/official_geometry_standard/G4/raw.npz'

def isolation(allowed,writable):
 isolate_prediction();allowed={Path(p).resolve() for p in allowed};writable=[Path(p).resolve() for p in writable];reads=set()
 def hook(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p==r or p.is_relative_to(r) for r in writable):return
  if any(p==ROOT/r or p.is_relative_to(ROOT/r) for r in ['inputs','outputs','reports','scoring_only']):
   if p not in allowed:raise PermissionError(f'Data separation forbids {p}')
   reads.add(str(p))
 sys.addaudithook(hook);return reads

def rawmesh():
 x=np.load(RAW);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def scale_stage():
 reads=isolation([RAW,RAW.parent/'fit_proxy.npz',ROOT/'inputs/camera.json',ROOT/'inputs/A_visible_mask.png',ROOT/'inputs/occluder_mask.png'],[OUT/'observation',REP/'observation'])
 OUT.mkdir(exist_ok=False);(OUT/'observation').mkdir();(REP/'observation').mkdir(parents=True)
 cam=read_json(ROOT/'inputs/camera.json');assert cam['projection']=='orthographic'
 # Deliberately ignore camera world frame, center and depth plane. Only span/resolution calibrate length.
 span=float(cam['span_mm']);n=int(cam['resolution']);visible=np.asarray(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;occ=np.asarray(Image.open(ROOT/'inputs/occluder_mask.png'))>0
 assert visible.shape==(n,n)
 m=rawmesh();center=(m.vertices.min(0)+m.vertices.max(0))/2;proxy=np.load(RAW.parent/'fit_proxy.npz');h=trimesh.Trimesh(proxy['vertices'],proxy['faces'],process=False);hv=h.vertices-center
 # Surface support points accelerate coarse exploration; exact convex hull is used for refinement.
 k=np.arange(384);zz=1-2*(k+.5)/len(k);phi=k*np.pi*(3-np.sqrt(5));directions=np.column_stack([np.sqrt(1-zz**2)*np.cos(phi),np.sqrt(1-zz**2)*np.sin(phi),zz])
 support=np.unique(np.argmax(hv@directions.T,axis=0));coarse=trimesh.Trimesh(hv[support],process=False).convex_hull
 targets={}
 for res in [128,384,768]:
  targets[res]=(np.asarray(Image.fromarray(visible).resize((res,res),Image.Resampling.NEAREST)),np.asarray(Image.fromarray(occ).resize((res,res),Image.Resampling.NEAREST)))
 def mask_for(x,R0,res,exact):
  R=Rotation.from_rotvec(x[:3]).as_matrix()@R0;vtx=hv if exact else coarse.vertices;faces=h.faces if exact else coarse.faces
  p=vtx@R.T*np.exp(x[3]);p[:,:2]+=x[4:6]
  p[:,0]=p[:,0]/span*res+res/2;p[:,1]=res/2-p[:,1]/span*res
  _,ids,_=raster(p,faces.astype(np.int32),np.zeros((len(faces),3),np.uint8),res)
  return ids>=0,R
 def objective(x,R0,res=128,exact=False):
  mask,_=mask_for(x,R0,res,exact);target,ignore=targets[res];valid=~ignore
  return 1-float((mask&target&valid).sum()/max(((mask|target)&valid).sum(),1))
 yy,xx=np.where(visible);width=max(np.ptp(xx),np.ptp(yy))*span/n
 pos=np.array([(xx.max()+xx.min()+1)/2-n/2,n/2-(yy.max()+yy.min()+1)/2])*span/n
 starts=[]
 for perm in itertools.permutations(range(3)):
  for signs in itertools.product([-1,1],repeat=3):
   R0=np.eye(3)[list(perm)]*np.array(signs)[:,None]
   if np.linalg.det(R0)<.5:continue
   s=width/np.max(np.ptp(hv@R0.T,axis=0)[:2]);x=np.r_[np.zeros(3),np.log(s),pos]
   starts.append((R0,x))
 results=[]
 for index,(R0,x) in enumerate(starts):
  bounds=[(-1.55,1.55)]*3+[(x[3]-.4,x[3]+.4),(-span*.15,span*.15),(-span*.15,span*.15)]
  opt=minimize(objective,x,args=(R0,),method='Powell',bounds=bounds,options={'maxiter':32,'xtol':.0005,'ftol':1e-5})
  results.append((float(opt.fun),index,R0,opt.x,bounds));print('coarse',index,1-opt.fun,np.exp(opt.x[3]),flush=True)
 # Keep multiple competing orientations; no B or hidden truth selects an observation pose.
 refined=[]
 for _,index,R0,x,bounds in sorted(results,key=lambda r:r[0])[:12]:
  opt=minimize(objective,x,args=(R0,384,True),method='Powell',bounds=bounds,options={'maxiter':32,'xtol':.0002,'ftol':2e-6})
  score=1-objective(opt.x,R0,768,True);R=Rotation.from_rotvec(opt.x[:3]).as_matrix()@R0
  refined.append({'start':index,'hull_IoU_768':score,'scale_mm_per_model_unit':float(np.exp(opt.x[3])),'observation_rotation_local_to_camera':R.tolist(),'observation_xy_mm':opt.x[4:6].tolist()})
  print('refined',index,score,np.exp(opt.x[3]),flush=True)
 # Compare exact dense silhouettes, so missing/concave surfaces aren't silently replaced by hulls.
 displaycam={'frame':np.eye(3).tolist(),'center_mm':[0,0,0],'span_mm':span,'resolution':n}
 ranked=[]
 for r in sorted(refined,key=lambda r:-r['hull_IoU_768']):
  R=np.array(r['observation_rotation_local_to_camera']);obs=(m.vertices-center)@R.T*r['scale_mm_per_model_unit'];obs[:,:2]+=r['observation_xy_mm']
  im,ids,_=render(obs,m.faces,displaycam);mask=ids>=0
  r['dense_IoU_768']=float((mask&visible&~occ).sum()/max(((mask|visible)&~occ).sum(),1));ranked.append(r)
 ranked.sort(key=lambda r:-r['dense_IoU_768']);best=ranked[0];eligible=[r for r in ranked if r['dense_IoU_768']>=best['dense_IoU_768']-.005];values=[r['scale_mm_per_model_unit'] for r in eligible]
 R=np.array(best['observation_rotation_local_to_camera']);obs=(m.vertices-center)@R.T*best['scale_mm_per_model_unit'];obs[:,:2]+=best['observation_xy_mm'];im,ids,_=render(obs,m.faces,displaycam)
 Image.fromarray(im).save(REP/'observation/best_observation.png')
 from scipy.ndimage import binary_erosion,binary_dilation
 mask=ids>=0;edge=mask&~binary_erosion(mask);target=visible&~binary_erosion(visible);allowed=~binary_dilation(occ,iterations=3)
 overlay=np.full((n,n,3),255,np.uint8);overlay[visible]=[200,205,210];overlay[occ]=[235,175,75];overlay[edge&allowed]=[230,40,40];overlay[target&allowed]=[20,185,65]
 Image.fromarray(overlay).save(REP/'observation/contour_overlay.png')
 record={'source_sha256':digest(RAW),'method':'24 signed-axis coarse hull starts; top12 12000-face nonconvex mesh refinement; full mesh validation; only uniform scale transferred',
 'used_camera_fields':['projection','span_mm','resolution'],'ignored_camera_fields':['frame','center_mm','depth_reference'],
 'raw_center_for_observation_only':center.tolist(),'best':best,'candidates':ranked,'near_best_IoU_tolerance':.005,
 'near_best_scale_min':min(values),'near_best_scale_max':max(values),'near_best_count':len(values),
 'relative_scale_spread':(max(values)-min(values))/best['scale_mm_per_model_unit'],
 'uncertainty_note':'multi-start near-optimum spread, NOT a confidence interval or proof of unique scale',
 'original_image_pixels_per_mm':n/span,'data_inputs_read':sorted(reads)}
 save_json(OUT/'observation/fit.json',record)
 # Transfer file contains no observation pose or image location.
 transfer={'schema':'scale_only_v1','scale_mm_per_model_unit':best['scale_mm_per_model_unit'],'near_best_scale_range':[min(values),max(values)],
 'relative_scale_spread':record['relative_scale_spread'],'source_mesh_sha256':record['source_sha256'],'provenance':'calibrated visible silhouette; pose discarded; uniform scaling only'}
 # Publish outside observation directory with a separate explicit write allowed by audit.
 global_transfer=OUT/'observation/scale_only.json';save_json(global_transfer,transfer)
 print('scale complete',json.dumps(transfer),flush=True)


if __name__=='__main__':scale_stage()
