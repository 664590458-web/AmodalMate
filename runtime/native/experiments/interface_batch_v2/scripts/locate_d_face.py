"""Locate a concentric bore hypothesis from a planar D-face, not a global cylinder."""
from common import *
from geometry import basis,unit,render
from scipy.spatial import ConvexHull,cKDTree
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
import numpy as np
OUT=ROOT/'outputs/d_face_rule_v1';REP=ROOT/'reports/d_face_rule_v1'

def fit_d(pts):
 hull=pts[ConvexHull(pts).vertices];ends=np.roll(hull,-1,axis=0);lens=np.linalg.norm(ends-hull,axis=1);cum=np.r_[0,np.cumsum(lens)];ts=np.arange(240)*cum[-1]/240;ix=np.searchsorted(cum,ts,side='right')-1;pp=hull[ix]+((ts-cum[ix])/lens[ix])[:,None]*(ends[ix]-hull[ix]);center=pp.mean(0);scale=np.linalg.norm(np.ptp(pp,axis=0));p=(pp-center)/scale;tree=cKDTree(p);records=[]
 def decode(z):
  t=z[4];R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);q=(p-z[:2])@R;return q,R
 def dist(z):
  q,R=decode(z);r,L=z[2:4];x,y=q.T;arc=np.where(x<=0,abs(np.linalg.norm(q,axis=1)-r),np.sqrt(x*x+(abs(y)-r)**2));flank=np.sqrt((x-np.clip(x,0,L))**2+(abs(y)-r)**2);back=np.sqrt((x-L)**2+(y-np.clip(y,-r,r))**2);d=np.minimum(np.minimum(arc,flank),back)
  a=np.linspace(np.pi/2,3*np.pi/2,61);t=np.linspace(0,1,31);boundary=np.vstack([np.column_stack([r*np.cos(a),r*np.sin(a)]),np.column_stack([L*t,np.full(len(t),r)]),np.column_stack([L*t,np.full(len(t),-r)]),np.column_stack([np.full(len(t),L),(2*t-1)*r])]);return np.r_[d,tree.query(boundary@R.T+z[:2])[0]]
 for theta in np.arange(16)*2*np.pi/16:
  R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]);q=p@R;lo=q.min(0);hi=q.max(0);r=(hi[1]-lo[1])/2;L=max(hi[0]-lo[0]-r,.05);c=R@np.array([lo[0]+r,(lo[1]+hi[1])/2]);z=np.clip(np.r_[c,r,L,theta],np.array([-1,-1,.08,.04,theta-.65])+1e-8,np.array([1,1,.8,1.2,theta+.65])-1e-8);res=least_squares(dist,z,bounds=([-1,-1,.08,.04,theta-.65],[1,1,.8,1.2,theta+.65]),max_nfev=160,loss='soft_l1',f_scale=.015);q,rot=decode(res.x);r,L=res.x[2:4];arc=np.mean(q[:,0]<-.1*r);up=np.mean((q[:,0]>.05*L)&(q[:,0]<.95*L)&(q[:,1]>.8*r));down=np.mean((q[:,0]>.05*L)&(q[:,0]<.95*L)&(q[:,1]<-.8*r));back=np.mean(q[:,0]>.95*L);rmse=float(np.sqrt(np.mean(dist(res.x)**2)));row={'center_2d':(res.x[:2]*scale+center).tolist(),'radius':float(r*scale),'straight_extension':float(L*scale),'rotation_2d':rot.tolist(),'relative_boundary_rmse':rmse,'boundary_support_fractions':{'arc':float(arc),'top_flank':float(up),'bottom_flank':float(down),'back':float(back)},'passed':bool(rmse<.025 and arc>.2 and min(up,down)>.06 and back>.08)};records.append(row)
 best=min(records,key=lambda r:(not r['passed'],r['relative_boundary_rmse']));return best,pp

def main():
 isolate_prediction(block_b=True);OUT.mkdir(exist_ok=False);REP.mkdir(parents=True,exist_ok=False);raw=ROOT/'outputs/G4/raw.npz';x=np.load(raw);v=x['vertices'].astype(float);f=x['faces'];rng=np.random.default_rng(42);ids=rng.choice(len(f),150000,replace=False);tri=v[f[ids]];nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(nn,axis=1);nn/=np.maximum(area[:,None],1e-15);p=tri.mean(1);diag=np.linalg.norm(np.ptp(v,axis=0));records=[]
 save_json(OUT/'protocol.json',{'rule':'planar D-face; semicircle center is hypothetical hole center; face normal is bore axis','GT_used':False,'B_used_for_localization':False,'image_registration_used':False,'axes':'six native bounding planes; limitation: axis-aligned planar faces only','plane_band_relative_diagonal':.003,'normal_tolerance_deg':8,'max_relative_D_boundary_rmse':.025,'source_sha256':digest(raw),'seed':42})
 for ax in range(3):
  for sign in [-1,1]:
   a=np.eye(3)[ax]*sign;P=basis(a);proj=p@a;end=float((v@a).max());sel=(end-proj<.003*diag)&(abs(nn@a)>np.cos(np.radians(8)));n=int(sel.sum())
   if n<200:records.append({'id':f'axis{ax}_{sign}','planar_samples':n,'passed':False,'reason':'insufficient_large_planar_face'});continue
   local=tri[sel].reshape(-1,3);q=local@P;foot=q[:,:2];fit,boundary=fit_d(foot);origin=P@np.r_[fit['center_2d'],np.median(q[:,2])];record=dict(fit,id=f'axis{ax}_{sign}',plane_normal=a.tolist(),hole_center_native=origin.tolist(),planar_samples=n,footprint_area_native=float(ConvexHull(foot).volume),plane_depth_native=float(np.median(q[:,2])));records.append(record);np.savez_compressed(OUT/(record['id']+'_boundary.npz'),points_2d=boundary,basis=P);print(record['id'],'Dfit',fit['relative_boundary_rmse'],'passed',fit['passed'],flush=True)
 retained=[r for r in records if r['passed']];save_json(OUT/'prediction.json',{'records':records,'candidate_faces':retained,'target_rule':'side planar D-shaped face; circle-center bore assumption','unique_geometric_face':len(retained)==1,'GT_used':False,'mesh_edited':False,'not_proof_of_true_hole_position':True})
 # Orthographic view perpendicular to each candidate face is visualization only.
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 for row in retained:
  P=basis(row['plane_normal']);qq=v@P;center=P@np.r_[(qq[:,:2].min(0)+qq[:,:2].max(0))/2,0];span=float(np.max(np.ptp(qq[:,:2],axis=0))*1.15);im,_,_=render(v,f,{'frame':P,'center_mm':center,'span_mm':span,'resolution':640});img=Image.fromarray(im);d=ImageDraw.Draw(img);o=np.array(row['hole_center_native']);uv=(o-center)@P;cx,cy=320+uv[0]/span*640,320-uv[1]/span*640;rad=row['radius']/span*640;d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),outline='#15cf9b',width=2);d.line((cx-12,cy,cx+12,cy),fill='#ff2444',width=3);d.line((cx,cy-12,cx,cy+12),fill='#ff2444',width=3);d.text((12,12),'D-face rule: red cross = proposed bore center',font=font,fill='black');img.save(REP/(row['id']+'.png'))
 save_json(OUT/'frozen.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.iterdir() if p.is_file()}});print('COMPLETE candidate_faces',len(retained),flush=True)
if __name__=='__main__':main()
