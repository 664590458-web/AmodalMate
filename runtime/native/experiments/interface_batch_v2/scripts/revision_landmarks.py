"""Local contour evidence for a missing bore. No ground-truth access."""
from common import *
import numpy as np
sys.path.insert(0,str(ROOT.parent/'repair_vendor'))
from skimage.measure import EllipseModel
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation,binary_fill_holes,binary_erosion,binary_closing

def image_landmarks():
 visible=np.array(Image.open(ROOT/'inputs/A_visible_mask.png'))>0;occ=np.array(Image.open(ROOT/'inputs/occluder_mask.png'))>0;n=visible.shape[0]
 filled=binary_fill_holes(visible);ys,xs=np.where(filled&~binary_erosion(filled))
 pts=np.column_stack([xs,ys]).astype(float);good=~binary_dilation(occ,iterations=4)[pts[:,1].astype(int),pts[:,0].astype(int)];pts=pts[good]
 yy,xx=np.where(occ);roi=np.array([xx.mean(),yy.mean()]);rad=max(np.ptp(xx),np.ptp(yy))*1.75
 pts=pts[np.linalg.norm(pts-roi,axis=1)<rad];rng=np.random.default_rng(42);tree=cKDTree(pts);hyp=[]
 if len(pts)<20:return [],pts
 for _ in range(2200):
  pick=rng.choice(len(pts),6,replace=False)
  model=EllipseModel()
  try:
   if not model.estimate(pts[pick]):continue
   xc,yc,ra,rb,angle=model.params;c=np.array([xc,yc]);axes=np.array([ra,rb])
  except (ValueError,TypeError,np.linalg.LinAlgError):continue
  if not np.all(np.isfinite([*c,*axes,angle])):continue
  ix,iy=np.rint(c).astype(int)
  if not (0<=ix<n and 0<=iy<n and occ[iy,ix]):continue
  if axes.min()<5 or axes.max()>rad*1.4 or axes.min()/axes.max()<.25:continue
  R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]);theta=np.arange(180)*2*np.pi/180;curve=c+(np.column_stack([np.cos(theta),np.sin(theta)])*axes)@R.T
  dist=tree.query(curve)[0];support=dist<=2.;coverage=int(support.sum())*2
  rule='closed_round_support' if coverage>=240 and support.mean()>=.70 else None
  flank_checks=[]
  if rule is None and coverage>=140:
   # A rounded end need only expose a semicircle, but both tangent flanks must be visible.
   sup=binary_closing(np.tile(support,3),iterations=2)[180:360];runs=[]
   for j in np.flatnonzero(sup&~np.roll(sup,1)):
    k=0
    while k<180 and sup[(j+k)%180]:k+=1
    runs.append((k,j))
   if runs:
    k,j=max(runs);ends=[(j,-1),((j+k-1)%180,1)];dirs=[]
    for ix,sign in ends:
     t=theta[ix];tangent=sign*(R@np.array([-axes[0]*np.sin(t),axes[1]*np.cos(t)]));tangent/=np.linalg.norm(tangent);dirs.append(tangent)
     delta=pts-curve[ix];along=delta@tangent;perp=abs(delta[:,0]*tangent[1]-delta[:,1]*tangent[0]);sel=(along>2)&(along<.9*axes.max())&(perp<2.5);bins=np.unique(np.floor(along[sel]/max(axes.max()*.15,1)))
     flank_checks.append({'points':int(sel.sum()),'covered_bins':len(bins),'pass':bool(sel.sum()>=10 and len(bins)>=4)})
    if k*2>=140 and dirs[0]@dirs[1]>.85 and all(v['pass'] for v in flank_checks):rule='rounded_end_with_two_tangent_flanks'
  if rule is None:continue
  q=(pts-c)@R/axes;err=abs(np.linalg.norm(q,axis=1)-1)*axes.min();inliers=err<=2
  # Reject unstable ellipses from short arcs, regardless of fit residual.
  row={'center_px':c.tolist(),'radii_px':axes.tolist(),'angle_deg':float(np.degrees(angle)),'arc_coverage_deg':coverage,'arc_support_fraction':float(support.mean()),'arc_mean_error_px':float(np.minimum(dist,8).mean()),'visible_contour_points':int(inliers.sum()),'landmark_rule':rule,'tangent_flanks':flank_checks,'evidence':'visible exterior contour; concentric hidden hole remains a hypothesis'}
  hyp.append(row)
 hyp.sort(key=lambda x:(-x['arc_support_fraction'],x['arc_mean_error_px']));kept=[]
 for h in hyp:
  if any(np.linalg.norm(np.array(h['center_px'])-k['center_px'])<3 and abs(max(h['radii_px'])/max(k['radii_px'])-1)<.08 for k in kept):continue
  kept.append(h)
  if len(kept)>=4:break
 return kept,pts

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/rule_revision_v1';out.mkdir(exist_ok=True);hyp,pts=image_landmarks();save_json(out/'image_landmarks.json',{'candidates':hyp,'GT_used':False,'mask_center_used_as_hole':False})
 im=Image.open(ROOT/'inputs/A_occluded.png').convert('RGB');d=ImageDraw.Draw(im)
 for p in pts:d.point(tuple(p),fill=(40,210,90))
 for h in hyp[:1]:
  a=np.radians(h['angle_deg']);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);t=np.linspace(0,2*np.pi,180);curve=np.array(h['center_px'])+(np.column_stack([np.cos(t),np.sin(t)])*h['radii_px'])@R.T;d.line([tuple(x) for x in curve],fill=(240,40,40),width=2);c=np.array(h['center_px']);d.ellipse((*(c-4),*(c+4)),fill=(240,40,40))
 im.save(out/'image_landmark.png');print(json.dumps({'case':ROOT.name,'candidates':hyp},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
