"""CPU-only bounded case061 correspondence probe. No GT, no assembly pose, no mesh edit."""
from common import *
from geometry import render, unit, basis
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from PIL import Image, ImageDraw, ImageFont
import numpy as np

OUT=ROOT/'outputs/region_probe_v1'
REP=ROOT/'reports/region_probe_v1'

def main():
 isolate_prediction();OUT.mkdir(exist_ok=False);REP.mkdir(parents=True,exist_ok=False)
 names=['inputs/A_occluded.png','inputs/A_visible_mask.png','inputs/occluder_mask.png','inputs/camera.json','inputs/B_fit.json','outputs/correspondence/observation_only.json','outputs/official_geometry_standard/G4/fit_proxy.npz','outputs/solid_repair_final/raw.npz','outputs/scale_then_axis_v1/observation/fit.json','outputs/scale_then_axis_v1/observation/scale_only.json']
 hashes={n:digest(ROOT/n) for n in names}
 protocol={'seed':42,'GPU':False,'new_generation':False,'fixed_scale':True,'GT_used':False,'assembly_pose':False,'objective':'visible silhouette only; hidden pixels excluded; RGB checked separately with original gate', 'translation_bound_fraction_of_span':.15,'rotation_delta_bound_rad':.55,'old_gate':{'IoU_min':.97,'RGB_MAE_max':.03,'RGB_delta_max':.002},'diagnostic_near_best_IoU_delta':.005,'candidate_rule':'uniform image grid inside original mask, not mask center; B radius; perpendicular-to-local-plane hypothesis only; no accepted edit without correspondence','input_sha256':hashes}
 save_json(OUT/'protocol.json',protocol)
 old=read_json(ROOT/'outputs/correspondence/observation_only.json');scale=old['scale'];span=old['span_mm'];center=np.array(old['center_native']);x=np.load(ROOT/'outputs/official_geometry_standard/G4/fit_proxy.npz');v=(x['vertices']-center)*scale;f=x['faces'];rgb=Image.open(ROOT/'inputs/A_occluded.png').convert('RGB');occim=Image.open(ROOT/'inputs/occluder_mask.png');visim=Image.open(ROOT/'inputs/A_visible_mask.png');targets={}
 for n in [128,256,768]:
  occ=np.array(occim.resize((n,n),Image.Resampling.NEAREST))>0;valid=~binary_dilation(occ,iterations=max(1,round(3*n/768)));vis=np.array(visim.resize((n,n),Image.Resampling.NEAREST))>0
  targets[n]=(vis,valid,np.array(rgb.resize((n,n),Image.Resampling.BILINEAR)).astype(float),occ)
 def project(vertices,R,xy):
  q=vertices@R.T;q[:,:2]+=xy;return q
 def image(vertices,faces,R,xy,n):
  return render(project(vertices,R,xy),faces,{'frame':np.eye(3),'center_mm':[0,0,0],'span_mm':span,'resolution':n})
 def loss(z,R0,n):
  R=Rotation.from_rotvec(z[:3]).as_matrix()@R0;_,ids,_=image(v,f,R,z[3:],n);vis,valid,_,_=targets[n];pred=ids>=0
  return 1-float((pred&vis&valid).sum()/max(((pred|vis)&valid).sum(),1))
 starts=[(p['id'],np.array(p['R']),np.array(p['xy_mm'])) for p in old['records']]
 fit=read_json(ROOT/'outputs/scale_then_axis_v1/observation/fit.json')
 for k,p in enumerate(fit['candidates'][:4]):starts.append((f'scale_{k:02d}',np.array(p['observation_rotation_local_to_camera']),np.array(p['observation_xy_mm'])))
 rows=[]
 for name,R0,xy in starts:
  z=np.r_[np.zeros(3),xy];bounds=[(-.55,.55)]*3+[(-.15*span,.15*span)]*2
  a=minimize(loss,z,args=(R0,128),method='Powell',bounds=bounds,options={'maxiter':16,'xtol':.0008,'ftol':1e-5})
  b=minimize(loss,a.x,args=(R0,256),method='Powell',bounds=bounds,options={'maxiter':10,'xtol':.0004,'ftol':3e-6})
  options=[z,a.x,b.x];best=min(options,key=lambda q:loss(q,R0,256));R=Rotation.from_rotvec(best[:3]).as_matrix()@R0
  row={'id':name,'R':R.tolist(),'xy_mm':best[3:].tolist(),'proxy_IoU':1-loss(best,R0,768)};rows.append(row);print('REFINE',json.dumps(row),flush=True)
 save_json(OUT/'proxy_search.json',{'records':rows,'assembly_pose':False})
 # Full repaired mesh checks: distinct predictions retained, no proxy-only acceptance.
 dense=np.load(ROOT/'outputs/solid_repair_final/raw.npz');dv=(dense['vertices']-center)*scale;df=dense['faces'];selected=[]
 for row in sorted(rows,key=lambda r:-r['proxy_IoU']):
  R=np.array(row['R']);xy=np.array(row['xy_mm'])
  if any(Rotation.from_matrix(R@np.array(p['R']).T).magnitude()<.035 and np.linalg.norm(xy-np.array(p['xy_mm']))<1 for p in selected):continue
  selected.append(row)
  if len(selected)>=6:break
 records=[];renders={};surfaces={};vis,valid,truth,occ=targets[768];B=read_json(ROOT/'inputs/B_fit.json');radius=B['radius_mm'];grid=np.arange(16,768,32);rng=np.random.default_rng(42)
 for row in selected:
  R=np.array(row['R']);xy=np.array(row['xy_mm']);im,ids,depth=image(dv,df,R,xy,768);pred=ids>=0;area=(pred|vis)&valid;row['visible_IoU']=float((pred&vis&valid).sum()/max(area.sum(),1));row['RGB_MAE']=float(abs(im.astype(float)-truth)[area].mean()/255);row['original_gate_passed']=row['visible_IoU']>=.97 and row['RGB_MAE']<=.03
  Image.fromarray(im).save(OUT/(row['id']+'.png'));renders[row['id']]=im
  # A point map on frontmost surface; only hypotheses until pose passes.
  yy,xx=np.where(occ&pred);q=np.column_stack([(xx+.5-384)*span/768,(384-yy-.5)*span/768,depth[yy,xx]]);local=(q-np.r_[xy,0])@R
  if len(local)>3000:local=local[rng.choice(len(local),3000,replace=False)]
  surfaces[row['id']]=local;np.savez_compressed(OUT/(row['id']+'_conditional_surface.npz'),points_local_mm=local)
  # Fit a nearby supporting plane to visible-only generated pixels, never hidden target geometry.
  band=binary_dilation(occ,iterations=48)&~occ&vis&pred;by,bx=np.where(band);p=np.column_stack([(bx+.5-384)*span/768,(384-by-.5)*span/768,depth[by,bx]])
  if len(p)>4000:p=p[rng.choice(len(p),4000,replace=False)]
  plane=None
  if len(p)>=100:
   best_ids=np.zeros(len(p),bool)
   for _ in range(160):
    tri=p[rng.choice(len(p),3,replace=False)];a=np.cross(tri[1]-tri[0],tri[2]-tri[0]);length=np.linalg.norm(a)
    if length<1e-8:continue
    a/=length;inside=abs((p-tri[0])@a)<=.02*radius
    if inside.sum()>best_ids.sum():best_ids=inside
   if best_ids.sum()>=100:
    pp=p[best_ids];o=pp.mean(0);_,_,vt=np.linalg.svd(pp-o,full_matrices=False);a=vt[-1];a*=1 if a[2]>=0 else -1;residual=abs((pp-o)@a);plane={'normal_camera':a.tolist(),'support_fraction':float(best_ids.mean()),'p95_mm':float(np.percentile(residual,95)),'conditional_axis_local':(a@R).tolist(),'condition':'hole perpendicular to nearby generated visible plane, not identified true hole axis'}
  candidates=[]
  if plane and plane['support_fraction']>=.35 and plane['p95_mm']<=.02*radius and abs(plane['normal_camera'][2])>=.3:
   a=np.array(plane['normal_camera']);axes=basis(a)[:,:2];theta=np.arange(96)*2*np.pi/96;ring=radius*np.column_stack([np.cos(theta),np.sin(theta)])@axes.T
   for y in grid:
    for x0 in grid:
     if not (occ[y,x0] and pred[y,x0]):continue
     o=np.array([(x0+.5-384)*span/768,(384-y-.5)*span/768,depth[y,x0]]);points=o+ring;uv=np.column_stack([384+points[:,0]/span*768,384-points[:,1]/span*768]);ij=np.floor(uv).astype(int)
     if np.any((ij<0)|(ij>=768)):continue
     # Only a front-opening screen. Whole cut containment, support, and back wall still unvalidated.
     if not np.all(occ[ij[:,1],ij[:,0]]&pred[ij[:,1],ij[:,0]]):continue
     candidates.append({'pixel':[int(x0),int(y)],'origin_local_mm':((o-np.r_[xy,0])@R).tolist(),'axis_local':(a@R).tolist(),'diameter_mm':2*radius,'status':'front_opening_screen_only_not_cut_approved'})
  row['nearby_visible_plane']=plane;row['conditional_grid_candidates']=candidates;row['ROI_front_surface_pixels']=len(xx);records.append(row);print('DENSE',row['id'],row['visible_IoU'],row['RGB_MAE'],'grid',len(candidates),flush=True)
 best_iou=max(r['visible_IoU'] for r in records);near=[r for r in records if r['visible_IoU']>=best_iou-.005];best_rgb=min(r['RGB_MAE'] for r in records);accepted=[r for r in records if r['original_gate_passed'] and r['RGB_MAE']<=best_rgb+.002]
 from scipy.spatial import cKDTree
 distances=[]
 for i,a in enumerate(near):
  for b in near[i+1:]:
   aa=surfaces[a['id']];bb=surfaces[b['id']];dd=np.r_[cKDTree(aa).query(bb)[0],cKDTree(bb).query(aa)[0]];distances.append({'a':a['id'],'b':b['id'],'median_mm':float(np.median(dd)),'p95_mm':float(np.percentile(dd,95))})
 result={'status':'correspondence_unresolved' if not accepted else 'conditional_correspondence_requires_cut_validation','scale_mm_per_unit':scale,'B_diameter_mm':2*radius,'records':records,'diagnostic_near_best':[r['id'] for r in near],'accepted_observation_hypotheses':[r['id'] for r in accepted],'regional_pair_distances':distances,'GT_used':False,'assembly_solved':False,'mesh_edited':False,'candidate_screen_limit':'front projected ring only; does not establish hole center or validate full cylinder; no drilling performed','inputs_unchanged':all(digest(ROOT/n)==h for n,h in hashes.items())}
 save_json(OUT/'result.json',result)
 save_json(OUT/'geometry_transfer.json',{'regions':[],'reason':'no validated bore center / full cut; conditional point clouds diagnostic only','contains_observation_pose':False})
 save_json(OUT/'frozen.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}})
 # Compact diagnostic: original, best render, projected admissible front-opening centers.
 best=max(records,key=lambda r:r['visible_IoU']);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22);canvas=Image.new('RGB',(1536,565),'white');d=ImageDraw.Draw(canvas);yy,xx=np.where(occ);box=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()))
 panels=[rgb,Image.fromarray(renders[best['id']]),Image.fromarray(renders[best['id']])]
 for k,panel in enumerate(panels):
  panel=panel.copy();pd=ImageDraw.Draw(panel);pd.rectangle(box,outline='#e49525',width=3)
  if k==2:
   for c in best['conditional_grid_candidates']:
    x0,y=c['pixel'];pd.ellipse((x0-5,y-5,x0+5,y+5),fill='#ff3255')
  canvas.paste(panel.resize((512,512)),(512*k,42))
 for k,label in enumerate(['Occluded input','Best observation fit','Conditional centers (NOT accepted)']):d.text((512*k+10,10),label,font=font,fill='black')
 canvas.save(REP/'comparison.jpg',quality=94)
 ncan=len(best['conditional_grid_candidates']);text=f'''# case_061：缺失孔定位尝试\n\n**结论：{'观察对应仍未通过，不能确定可靠孔位，不执行开孔。' if not accepted else '存在条件观察对应，但孔位与完整切削仍待验证。'}**\n\n只复用原 MM 和 TRELLIS 结果，没有重新生成，没有使用 GPU，没有读取 A 真值。\n\n## 本次做了什么\n\n之前的观察匹配平移限制为 ±3 mm，多个结果碰到边界。本次保持已有尺度不变，把观察平移搜索扩到 ±{.15*span:.2f} mm，并从 {len(starts)} 个起点优化可见轮廓；遮挡内部完全不参与拟合。观察姿态只用于掩码对应，不用于装配。\n\n随后在掩码旁的可见生成表面拟合局部平面，**假设孔垂直于该平面**，按 B 的 {2*radius:.1f} mm 直径筛选均匀网格上的候选中心。没有把掩码中心当作真实孔心。候选只通过孔口投影筛查，尚未验证整个孔道、背面与支撑厚度。\n\n## 结果\n\n| 检查 | 之前 | 本次 |\n|---|---:|---:|\n| 最佳可见轮廓 IoU | {max(p['visible_IoU'] for p in old['records']):.4f} | {best_iou:.4f} |\n| 最低 RGB 误差 | {min(p['RGB_MAE'] for p in old['records']):.4f} | {best_rgb:.4f} |\n| 通过原对应门槛的观察假设 | 0 | {len(accepted)} |\n\n表中最佳 IoU 与最低 RGB 误差可能来自不同假设。原门槛保持 IoU ≥ 0.97、RGB 误差 ≤ 0.03。生成表面形状与渲染法向都会影响 RGB，因此 RGB 不通过不能单独证明孔位错误；本次仍不以放宽门槛换取成功。\n\n最佳轮廓假设下有 **{ncan} 个条件孔口中心**通过初筛。它们是位置假设，不是检测到的孔；B 直径和区域范围不能据此选出唯一中心。近优区域间的距离记录见 result.json，反映局部搜索得到的歧义，不是完备搜索或置信区间。\n\n**没有改动原网格，没有生成已装配模型，也没有填写 GT 孔位误差。** 下一步若要求可靠唯一孔位，需要孔缘等额外可见证据，或一个孔心到外边缘的尺寸约束。\n\n![输入、观察匹配与条件候选](comparison.jpg)\n'''
 (REP/'README.md').write_text(text)
 print('COMPLETE',result['status'],'bestIoU',best_iou,'minRGB',best_rgb,'bestCandidates',ncan,flush=True)
if __name__=='__main__':main()
