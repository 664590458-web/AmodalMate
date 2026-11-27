"""Detect local exterior round supports, rather than requiring a pre-existing hole."""
from common import *
from geometry import basis,unit
from interfaces import axis_candidates
from scipy.optimize import least_squares
import numpy as np,trimesh

def round_supports(m,r,min_coverage=240):
 rng=np.random.default_rng(42);ids=rng.choice(len(m.faces),size=min(16000,max(4000,len(m.faces)*3)),p=m.area_faces/m.area);p=m.triangles_center[ids];norm=m.face_normals[ids];found=[];diag=[]
 for a in axis_candidates(norm):
  planar_fraction=float((abs(norm@a)>np.cos(np.radians(12))).mean())
  if planar_fraction<.15:continue
  P=basis(a);q=p@P;nn=norm@P;valid=(abs(nn[:,2])<.3);x=q[valid];n=nn[valid,:2];n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
  if len(x)<80:continue
  pairs=rng.integers(len(x),size=(4000,2));dp=x[pairs[:,0],:2]-x[pairs[:,1],:2];dn=n[pairs[:,0]]-n[pairs[:,1]];den=(dn*dn).sum(1);rad=(dp*dn).sum(1)/np.maximum(den,1e-9);err=np.linalg.norm(dp-rad[:,None]*dn,axis=1);ok=(den>.3)&(rad>1.2*r)&(rad<np.linalg.norm(m.extents))&(err<.15*rad)
  radii=rad[ok];center=(x[pairs[ok,0],:2]-radii[:,None]*n[pairs[ok,0]]+x[pairs[ok,1],:2]-radii[:,None]*n[pairs[ok,1]])/2
  if len(center)==0:continue
  tol=.3*r;keys=np.rint(np.column_stack([center,radii])/tol).astype(int);_,inv,cnt=np.unique(keys,axis=0,return_inverse=True,return_counts=True);seeds=[]
  for k in np.argsort(cnt)[::-1][:20]:
   seed=np.r_[np.median(center[inv==k],axis=0),np.median(radii[inv==k])]
   if any(np.linalg.norm(seed-t)<.4*r for t in seeds):continue
   seeds.append(seed)
  for seed in seeds[:8]:
   delta=x[:,:2]-seed[:2];dist=np.linalg.norm(delta,axis=1);dot=(delta*n).sum(1)/np.maximum(dist,1e-9);near=(abs(dist-seed[2])<.25*seed[2])&(dot>.8)
   if near.sum()<80:continue
   pts=x[near,:2];ns=n[near]
   def fun(c):
    d=pts-c[:2];return np.r_[np.linalg.norm(d,axis=1)-c[2],.3*(d-ns*c[2]).ravel()]
   opt=least_squares(fun,seed,loss='soft_l1',f_scale=.04*seed[2],max_nfev=60);c=opt.x
   if not 1.2*r<c[2]<np.linalg.norm(m.extents):continue
   delta=x[:,:2]-c[:2];dist=np.linalg.norm(delta,axis=1);dot=(delta*n).sum(1)/np.maximum(dist,1e-9);support=(abs(dist-c[2])<.10*c[2])&(dot>.9)
   if support.sum()<100:continue
   angle=np.arctan2(delta[support,1],delta[support,0]);bins=np.floor((angle+np.pi)*24/(2*np.pi)).astype(int)%24;coverage=len(np.unique(bins))*15;rmse=float(np.sqrt(np.mean((dist[support]-c[2])**2)))
   if coverage<min_coverage or rmse/c[2]>.08:continue
   z=np.quantile(x[support,2],[.05,.95]);origin=P@np.r_[c[:2],np.mean(z)]
   if any(abs(a@np.array(o['axis']))>.98 and np.linalg.norm(np.cross(origin-np.array(o['origin_mm']),a))<.3*r for o in found):continue
   found.append({'axis':a.tolist(),'origin_mm':origin.tolist(),'outer_radius_mm':float(c[2]),'angular_coverage_deg':coverage,'relative_radial_rmse':rmse/c[2],'support_samples':int(support.sum()),'parallel_face_sample_fraction':planar_fraction,'side_span_mm':float(np.ptp(z)),'evidence':'outward cylindrical side surface; proposed concentric bore is a hypothesis'})
  diag.append({'axis':a.tolist(),'side_samples':len(x),'radius_seeds':len(seeds)})
 return found,diag

def main():
 isolate_prediction();out=ROOT/'outputs/rule_revision_v1';image=read_json(out/'image_landmarks.json');scale=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json');obs=read_json(ROOT/'outputs/correspondence/observation_only.json');span=read_json(ROOT/'inputs/camera.json')['span_mm'];center=np.array(fit['raw_center_for_observation_only']);x=np.load(ROOT/'outputs/official_geometry_standard/G4/fit_proxy.npz');m=trimesh.Trimesh(x['vertices']*scale,x['faces'],process=False);cent=m.triangles_center;r=read_json(ROOT/'inputs/B_fit.json')['radius_mm'];rows=[]
 for hidx,h in enumerate(image['candidates']):
  for pose in obs['records']:
   R=np.array(pose['R']);xy=np.array(pose['xy_mm']);q=(cent-center*scale)@R.T;q[:,:2]+=xy;uv=np.column_stack([384+q[:,0]*768/span,384-q[:,1]*768/span]);sel=np.linalg.norm(uv-np.array(h['center_px']),axis=1)<max(h['radii_px'])*1.45
   if sel.sum()<80:continue
   local=m.submesh([np.flatnonzero(sel)],append=True,repair=False);found,diag=round_supports(local,r)
   row={'image_candidate':hidx,'observation_pose':pose['id'],'proposed_supports':found,'diagnostics':diag,'local_faces':int(sel.sum())};rows.append(row);print(ROOT.name,hidx,pose['id'],'supports',len(found),flush=True)
 save_json(out/'geometry_landmarks.json',{'rows':rows,'GT_used':False,'scope':'local exterior supports around projected input landmark; no global target-hole search'})
if __name__=='__main__':main()
