"""Map the explicitly designated MM D-face to generated planar face hypotheses."""
from common import *
from scipy.spatial import ConvexHull,cKDTree
from scipy.optimize import least_squares
from scipy.ndimage import binary_erosion
from geometry import basis
from PIL import Image,ImageDraw
import numpy as np
OUT=ROOT/'outputs/mm_face_bore_v1';REP=ROOT/'reports/mm_face_bore_v1'

def sample_hull(points,n=300):
 h=points[ConvexHull(points).vertices];e=np.roll(h,-1,axis=0);length=np.linalg.norm(e-h,axis=1);cum=np.r_[0,np.cumsum(length)];t=np.arange(n)*cum[-1]/n;i=np.searchsorted(cum,t,side='right')-1;return h[i]+((t-cum[i])/length[i])[:,None]*(e[i]-h[i])
def main():
 isolate_prediction();OUT.mkdir(exist_ok=False);REP.mkdir(parents=True,exist_ok=False)
 mask=np.array(Image.open(ROOT/'outputs/mm_target_face_v1/MM_front_face_mask.png'))>0;yy,xx=np.where(mask&~binary_erosion(mask));target=sample_hull(np.column_stack([xx+.5,yy+.5]));tree=cKDTree(target);diag=np.linalg.norm(np.ptp(target,axis=0));candidates=read_json(ROOT/'outputs/d_face_rule_v1/prediction.json')['candidate_faces'];s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];span=read_json(ROOT/'inputs/camera.json')['span_mm'];n=mask.shape[0];pxunit=s*n/span;records=[]
 protocol={'target':'user-marked MM front D-shaped side surface','target_mask_sha256':digest(ROOT/'outputs/mm_target_face_v1/MM_front_face_mask.png'),'method':'match actual generated face boundary to MM face boundary with planar affine projection; use fixed-scale physical-size consistency to reject small lookalike patches','max_normalized_boundary_rmse':.03,'maximum_affine_stretch_over_fixed_scale':1.25,'minimum_affine_stretch_over_fixed_scale':.75,'use_as_assembly_pose':False,'affine_changes_mesh':False,'GT_used':False,'old_suspended_selected_face_not_read':True,'concentricity_is_assumption':True}
 save_json(OUT/'protocol.json',protocol)
 for g in candidates:
  x=np.load(ROOT/'outputs/d_face_rule_v1'/(g['id']+'_boundary.npz'));R=np.array(g['rotation_2d']);radius=g['radius'];q=(x['points_2d']-g['center_2d'])@R/radius;cy=float((target[:,1].min()+target[:,1].max())/2);rpx=np.ptp(target[:,1])/2;cx=float(target[:,0].min()+rpx);initial=np.array([rpx,0,0,-rpx,cx,cy]);
  def residual(z):
   mapped=q@z[:4].reshape(2,2).T+z[4:];return np.r_[tree.query(mapped)[0],cKDTree(mapped).query(target)[0]]/diag
  fit=least_squares(residual,initial,max_nfev=250,loss='soft_l1',f_scale=.01,bounds=([.3*rpx,-.8*rpx,-.8*rpx,-1.8*rpx,0,0],[1.8*rpx,.8*rpx,.8*rpx,-.3*rpx,n,n]));A=fit.x[:4].reshape(2,2);sv=np.linalg.svd(A/radius,compute_uv=False);ratio=float(sv.max()/pxunit);err=float(np.sqrt(np.mean(residual(fit.x)**2)));cx,cy=fit.x[4:];inside=bool(mask[int(np.clip(cy,0,n-1)),int(np.clip(cx,0,n-1))]);ok=err<=.03 and .75<=ratio<=1.25 and inside;row={'face':g,'affine_pixels_per_radius':A.tolist(),'circle_center_MM_px':[float(cx),float(cy)],'normalized_boundary_rmse':err,'max_projected_stretch_over_fixed_scale':ratio,'center_inside_target_face':inside,'passed':ok};records.append(row);print(g['id'],'error',err,'stretch',ratio,'pass',ok,flush=True)
 accepted=[r for r in records if r['passed']];save_json(OUT/'face_correspondence.json',{'records':records,'accepted_face_ids':[r['face']['id'] for r in accepted],'certainty':'rule-based contour-and-size correspondence, not learned semantic labels or proof against all possible correspondences','assembly_pose_used':False,'GT_used':False})
 if len(accepted)!=1:raise RuntimeError('Target face not uniquely selected by independent MM contour-and-size check')
 row=accepted[0];g=row['face'];B=read_json(ROOT/'inputs/B_fit.json');record={'face_id':g['id'],'face':g,'center_native':g['hole_center_native'],'center_mm':(np.array(g['hole_center_native'])*s).tolist(),'axis_outward':g['plane_normal'],'radius_mm':B['radius_mm'],'scale_mm_per_unit':s,'MM_center_px':row['circle_center_MM_px'],'source_raw_mesh':str(ROOT/'outputs/G4/raw.npz'),'source_raw_sha256':digest(ROOT/'outputs/G4/raw.npz'),'source_solid_mesh':str(ROOT/'outputs/solid_repair_final/raw.npz'),'source_solid_sha256':digest(ROOT/'outputs/solid_repair_final/raw.npz'),'hypothesis':'concentric bore on the MM-designated planar D-face','previous_suspended_selection_used':False,'full_body_image_match_claimed':False,'whole_shape_accuracy_claimed':False,'GT_used':False,'source_prior_read':'all independently fitted planar D-faces, not previous selected_face.json'};save_json(OUT/'bore_spec.json',record)
 im=Image.open(ROOT/'outputs/mm/A_completed.png').convert('RGB');d=ImageDraw.Draw(im);angles=np.linspace(0,2*np.pi,240);rnorm=B['radius_mm']/(s*g['radius']);curve=np.column_stack([np.cos(angles),np.sin(angles)])*rnorm@np.array(row['affine_pixels_per_radius']).T+row['circle_center_MM_px'];d.line([tuple(v) for v in curve],fill='#ff3049',width=3);cx,cy=row['circle_center_MM_px'];d.line((cx-8,cy,cx+8,cy),fill='#ff3049',width=3);d.line((cx,cy-8,cx,cy+8),fill='#ff3049',width=3);im.save(REP/'MM_target_proposal.png');save_json(OUT/'frozen_spec.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.iterdir() if p.is_file()}});print('TARGET_SPEC_FROZEN',g['id'],flush=True)
if __name__=='__main__':main()
