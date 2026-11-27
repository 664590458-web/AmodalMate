"""Original generated geometry only: cross-section consistency of external round supports."""
from common import *
from geometry import unit,basis,render
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
import numpy as np
OUT=ROOT/'outputs/generated_support_v2';REP=ROOT/'reports/generated_support_v2'
def main():
 isolate_prediction(block_b=True);OUT.mkdir(exist_ok=False);REP.mkdir(parents=True,exist_ok=False)
 raw=ROOT/'outputs/G4/raw.npz';prior=ROOT/'outputs/generated_support_v1/result.json';allowed={raw,prior};reads=[]
 def guard(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p.is_relative_to(ROOT/k) for k in ['inputs','outputs','reports','scoring_only']):
   if p.is_relative_to(OUT) or p.is_relative_to(REP):return
   if p not in allowed:raise PermissionError('Structure fit may not use images, B, scale, assembly or GT: '+str(p))
   reads.append(str(p))
 sys.addaudithook(guard)
 protocol={'source_mesh_sha256':digest(raw),'prior_sha256':digest(prior),'seed':42,'section_count':5,'minimum_section_samples':80,'min_angular_coverage_deg':150,'max_section_relative_radial_rmse':.08,'max_center_drift_over_radius':.08,'max_radius_range_over_median':.10,'minimum_axial_span_over_radius':.5,'hole_concentricity':'explicit hypothesis, not observed hole','scope':'generated external support fits; no automatic target identity','B_used_for_proposal':False,'GT_used':False,'image_fit_used':False}
 save_json(OUT/'protocol.json',protocol);z=np.load(raw);v=z['vertices'];f=z['faces'];rng=np.random.default_rng(42);idx=rng.choice(len(f),min(400000,len(f)),replace=False);tri=v[f[idx]].astype(float);cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ar=np.linalg.norm(cross,axis=1);good=ar>1e-12;tri=tri[good];norm=cross[good]/ar[good,None];ar=ar[good];ids=rng.choice(len(tri),100000,p=ar/ar.sum());b=rng.random((len(ids),2));b[b.sum(1)>1]=1-b[b.sum(1)>1];p=tri[ids,0]+b[:,0,None]*(tri[ids,1]-tri[ids,0])+b[:,1,None]*(tri[ids,2]-tri[ids,0]);norm=norm[ids]
 prior_result=read_json(prior);cands=next(r['candidate_supports'] for r in prior_result['records'] if r['stage']=='TRELLIS raw output');rows=[]
 for c in cands:
  a=unit(c['axis']);o=np.array(c['origin_mm']);r=c['outer_radius_mm'];P=basis(a);q=(p-o)@P;nn=norm@P;rr=np.linalg.norm(q[:,:2],axis=1);radnorm=(q[:,:2]*nn[:,:2]).sum(1)/np.maximum(rr,1e-8);side=(abs(nn[:,2])<.3)&(radnorm>.8)&(abs(rr-r)<.2*r);zz=q[side,2];sections=[];reasons=[]
  if len(zz)<500:
   reasons.append('too_few_side_samples');bounds=[0.,0.]
  else:
   lo,hi=np.quantile(zz,[.05,.95]);bounds=[float(lo),float(hi)];edges=np.linspace(lo,hi,6)
   for k in range(5):
    sel=side&(q[:,2]>=edges[k])&(q[:,2]<edges[k+1]);pts=q[sel,:2];ns=nn[sel,:2];ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-9)
    if len(pts)<80:sections.append({'index':k,'sample_count':len(pts),'passed':False});continue
    def fun(x):
     d=pts-x[:2];return np.r_[np.linalg.norm(d,axis=1)-x[2],.25*(d-ns*x[2]).ravel()]
    fit=least_squares(fun,[0.,0.,r],loss='soft_l1',f_scale=.03*r,max_nfev=120,bounds=([-r,-r,.4*r],[r,r,1.6*r]));cx,cy,rad=fit.x;d=pts-fit.x[:2];dist=np.linalg.norm(d,axis=1);inliers=abs(dist-rad)<.1*rad;angles=np.arctan2(d[inliers,1],d[inliers,0]);cov=len(np.unique(np.floor((angles+np.pi)*24/(2*np.pi)).astype(int)%24))*15;rmse=float(np.sqrt(np.mean((dist[inliers]-rad)**2))/rad) if inliers.any() else 1.;sections.append({'index':k,'sample_count':len(pts),'inlier_count':int(inliers.sum()),'center_offset_native':[float(cx),float(cy)],'radius_native':float(rad),'coverage_deg':cov,'relative_radial_rmse':rmse,'passed':cov>=150 and rmse<=.08})
   if not all(t['passed'] for t in sections):reasons.append('section_round_support_insufficient')
  fits=[t for t in sections if 'radius_native' in t];refined=None;drift=spread=None
  if len(fits)==5:
   centers=np.array([t['center_offset_native'] for t in fits]);radii=np.array([t['radius_native'] for t in fits]);mid=np.median(centers,axis=0);rad=float(np.median(radii));drift=float(np.max(np.linalg.norm(centers-mid,axis=1))/rad);spread=float(np.ptp(radii)/rad)
   if drift>.08:reasons.append('circle_center_changes_along_axis')
   if spread>.10:reasons.append('support_radius_changes_along_axis')
   if np.ptp(bounds)/rad<.5:reasons.append('axial_support_too_short')
   oo=o+P@np.r_[mid,np.mean(bounds)];refined={'axis':a.tolist(),'origin_native':oo.tolist(),'outer_radius_native':rad,'support_axial_bounds_native':bounds}
  row={'id':c['id'],'original_support':c,'sections':sections,'max_center_drift_over_radius':drift,'radius_range_over_median':spread,'reasons':reasons,'passed_structure_screen':not reasons,'refined_support':refined,'target_identity':'unresolved; no image correspondence used','concentric_bore_is_assumption':True};rows.append(row);print(c['id'],'pass',not reasons,'drift',drift,'spread',spread,'reasons',reasons,flush=True)
 # Merge nearly identical axes. Keep competing perpendicular axes and separated centers.
 groups=[]
 for row in rows:
  if not row['passed_structure_screen']:continue
  c=row['refined_support'];a=np.array(c['axis']);o=np.array(c['origin_native']);rad=c['outer_radius_native'];same=None
  for g in groups:
   b=np.array(g['axis']);d=o-np.array(g['origin_native'])
   if abs(a@b)>.995 and np.linalg.norm(d-b*(d@b))<.1*min(rad,g['outer_radius_native']):same=g;break
  if same:same['members'].append(row['id'])
  else:groups.append(dict(c,id=f'structure_{len(groups):02d}',members=[row['id']]))
 result={'status':'conditional_geometry_candidates' if groups else 'no_stable_external_round_support','candidates':rows,'groups':groups,'data_files_read':sorted(set(reads)),'GT_used':False,'observation_pose_used':False,'B_used':False,'target_identity_solved':False,'source_mesh_sha256':digest(raw)};save_json(OUT/'structure.json',result)
 save_json(OUT/'frozen_structure.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.iterdir() if p.is_file()}})
 print('COMPLETE groups',len(groups),flush=True)
if __name__=='__main__':main()
