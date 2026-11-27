from common import *
from geometry import unit,basis
import numpy as np,trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

def topology(m):
 counts=np.bincount(m.edges_unique_inverse)
 return {'vertices':len(m.vertices),'faces':len(m.faces),'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'is_volume':bool(m.is_volume)}

def axis_candidates(normals):
 nn=normals.copy();sign=np.sign(nn[np.arange(len(nn)),np.argmax(abs(nn),axis=1)]);nn*=sign[:,None]
 key=np.rint(nn/.12).astype(int);u,inv,count=np.unique(key,axis=0,return_inverse=True,return_counts=True);axes=[]
 for k in np.argsort(count)[::-1][:80]:
  a=unit(nn[inv==k].mean(0))
  if any(abs(a@b)>np.cos(np.radians(12)) for b in axes):continue
  axes.append(a)
  if len(axes)==6:break
 return axes

def detect(m,r,expected):
 rng=np.random.default_rng(42);idx=rng.choice(len(m.faces),size=80000,p=m.area_faces/m.area);p=m.triangles_center[idx];norm=m.face_normals[idx];diag=float(np.linalg.norm(m.extents));axes=axis_candidates(norm);found=[];diagnostics=[]
 for ai,a in enumerate(axes):
  P=basis(a);q=p@P;nn=norm@P;planar=abs(nn[:,2])>np.cos(np.radians(12));valid=(abs(nn[:,2])<.2)&(np.linalg.norm(nn[:,:2],axis=1)>.95)
  x=q[valid];n=nn[valid,:2];n/=np.linalg.norm(n,axis=1)[:,None]
  diagnostics.append({'axis':a.tolist(),'parallel_plane_sample_fraction':float(planar.mean()),'cylindrical_candidate_samples':int(valid.sum())})
  if len(x)<80:continue
  votes=x[:,:2]+r*n;tol=max(.15*r,.001*diag);keys=np.floor(votes/tol).astype(int);u,inv,cnt=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
  seeds=[]
  for j in np.argsort(cnt)[::-1][:80]:
   center=np.median(votes[inv==j],axis=0)
   if any(np.linalg.norm(center-z)<.35*r for z in seeds):continue
   seeds.append(center)
   if len(seeds)>=30:break
  for seed in seeds:
   near=np.linalg.norm(votes-seed,axis=1)<.4*r
   if near.sum()<80:continue
   points=x[near,:2];norms=n[near]
   def residual(c):
    delta=points-c[:2];rr=np.linalg.norm(delta,axis=1);return np.r_[rr-c[2],.35*(delta+norms*c[2]).ravel()]
   fit=least_squares(residual,np.r_[seed,r],loss='soft_l1',f_scale=.05*r,max_nfev=60);center=fit.x[:2];rad=fit.x[2]
   if not .65*r<=rad<=1.35*r:continue
   delta=x[:,:2]-center;dist=np.linalg.norm(delta,axis=1);dot=(delta*n).sum(1)/np.maximum(dist,1e-9)
   support=(abs(dist-rad)<.1*rad)&(dot<-.9)
   if support.sum()<80:continue
   angles=np.arctan2(delta[support,1],delta[support,0]);bins=np.floor((angles+np.pi)/(2*np.pi)*24).astype(int)%24;coverage=len(np.unique(bins))*15
   rmse=float(np.sqrt(np.mean((dist[support]-rad)**2)))
   if coverage<240 or rmse/rad>.08:continue
   zz=np.sort(x[support,2]);groups=np.split(zz,np.where(np.diff(zz)>max(.5*r,.01*diag))[0]+1);intervals=[[float(z.min()),float(z.max())] for z in groups if len(z)>=max(20,.03*len(zz)) and np.ptp(z)>.15*r]
   origin=P@np.r_[center,0.];duplicate=False
   for other in found:
    b=np.array(other['axis']);dd=origin-np.array(other['origin_mm']);perp=np.linalg.norm(dd-b*(dd@b))
    if abs(a@b)>.98 and perp<.3*r:duplicate=True;break
   if duplicate:continue
   found.append({'axis':a.tolist(),'origin_mm':origin.tolist(),'fitted_radius_mm':float(rad),'radial_rmse_mm':rmse,'normal_coverage_deg':coverage,'support_samples':int(support.sum()),'wall_intervals_mm':intervals,'wall_count':len(intervals),'matches_requested_class':len(intervals)==expected,'evidence':'inward radial normals and circular local surface, not whole-body center','axis_source':'local surface-normal clusters','axis_candidate':ai})
 found.sort(key=lambda x:(not x['matches_requested_class'],-x['normal_coverage_deg'],x['radial_rmse_mm']))
 return found[:6],diagnostics

def main():
 if (ROOT/'outputs/roi_tracking_v1/manifest.json').exists():
  raise RuntimeError('This case uses input-defined target ROI. The legacy global-hole search is disabled; image-to-mesh region correspondence must be supplied to a regional interface stage first.')
 isolate_prediction();raw=ROOT/'outputs/official_geometry_standard/G4/raw.npz';sf=ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json';obs=ROOT/'inputs/observation.json';bf=ROOT/'inputs/B_fit.json';out=ROOT/'outputs/interfaces';out.mkdir(exist_ok=False)
 allowed={p.resolve() for p in [raw,sf,obs,bf]}
 def guard(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p.is_relative_to(ROOT/k) for k in ['inputs','outputs','reports','scoring_only']) and not p.is_relative_to(out) and p not in allowed:raise PermissionError('Interface stage forbids image pose and other data: '+str(p))
 sys.addaudithook(guard)
 denied=[]
 for p in [ROOT/'scoring_only/ground_truth.json',sf.parent/'fit.json',ROOT/'inputs/camera.json',ROOT/'inputs/A_visible_mask.png']:
  try:open(p)
  except PermissionError:denied.append(str(p))
  else:raise RuntimeError('isolation failed')
 x=np.load(raw);scale=read_json(sf);assert scale['source_mesh_sha256']==digest(raw);s=scale['scale_mm_per_model_unit'];m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False)
 m.export(out/'A_uncut.glb');np.savez_compressed(out/'A_uncut.npz',vertices=m.vertices,faces=m.faces);top=topology(m);B=read_json(bf);r=B['radius_mm'];expected=1 if read_json(obs)['interface_class']=='single_wall' else 2
 found,diagnostics=detect(m,r,expected);models=[]
 for i,c in enumerate(found):
  c['id']=f'candidate_{i:02d}';c['status']='diagnostic_only';c['target_identity']='unresolved; other visible interfaces may satisfy the same geometry'
  if not c['matches_requested_class']:c['reason']='support wall count does not match requested class';continue
  if not m.is_volume:c['reason']='source mesh is not a valid solid';continue
  if c['fitted_radius_mm']>r:c['reason']='existing hole radius exceeds B; subtraction cannot repair an oversized hole';continue
  a=np.array(c['axis']);o=np.array(c['origin_mm']);z=(m.vertices-o)@a;P=basis(a);T=np.eye(4);T[:3,:3]=P;T[:3,3]=o+a*(z.min()+z.max())/2
  cutter=trimesh.creation.cylinder(radius=r,height=float(np.ptp(z)+4*r),sections=128,transform=T)
  try:
   edited=trimesh.boolean.difference([m,cutter],engine='manifold');et=topology(edited)
   if not et['is_volume']:raise RuntimeError('cut is not a valid solid')
   if len(edited.faces)==0:raise RuntimeError('cut removed entire body')
   edited.export(out/(c['id']+'.glb'));np.savez_compressed(out/(c['id']+'.npz'),vertices=edited.vertices,faces=edited.faces)
   c.update(status='edited_hypothesis',cut_radius_mm=r,topology=et,removed_volume_mm3=float(m.volume-edited.volume),output=c['id']+'.glb',primary=False)
   models.append(c['id'])
  except Exception as e:c.update(status='boolean_failed',reason=str(e))
 status='candidates_edited_target_ambiguous' if models else ('interface_localization_unresolved' if not found else 'no_applicable_edit')
 if not m.is_volume:status='invalid_generated_solid'
 record={'status':status,'primary_candidate':None,'assembly_pose_solved':False,'target_interface_identified':False,'geometry':top,'B_radius_mm':r,'expected_wall_count':expected,'scale_only':scale,'local_axis_diagnostics':diagnostics,'candidates':found,'edited_candidates':models,'denied_paths':denied,'GT_used':False,'observation_pose_used':False,'source_sha256':digest(raw),'rules':'local concave cylinder evidence; no global-center fallback; no shoulder prior; zero clearance'}
 save_json(out/'prediction.json',record);files={p.name:digest(p) for p in out.iterdir() if p.is_file()};save_json(out/'frozen_prediction.json',{'files':files,'timestamp':time.time()});print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
