"""Reporting only: package frozen case053 and case002 results, with no prediction feedback."""
from common import *
from geometry import render
from edit_localized_interface import radial_check
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh,csv,shutil

def load(p):
 x=np.load(p);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def main():
 P=PROJECT;out=P/'reports/case_053_case_002_comparison_v1';out.mkdir(exist_ok=False);(out/'models').mkdir();(out/'images').mkdir();sources={}
 def source(p):sources[str(p.relative_to(P))]=digest(p)
 checks=read_json(ROOT/'outputs/regional_interface_check_v1/frozen_final.json')
 for n,h in checks['files'].items():assert digest(ROOT/'outputs/regional_interface_check_v1'/n)==h
 metrics=read_json(ROOT/'reports/regional_interface_check_v1/metrics.json');regions=read_json(ROOT/'outputs/roi_surface_v1/regions.json');fit=read_json(P/'outputs/scale_then_axis_v1/observation/fit.json');geo=read_json(P/'outputs/scale_then_axis_v1/local_geometry/result.json');B=read_json(P/'inputs/B_fit.json');oldcam=read_json(P/'inputs/camera.json');Robs=np.array(fit['best']['observation_rotation_local_to_camera']);D=np.array(geo['models'][0]['rotation_local_to_display']);s=geo['transfer']['scale_mm_per_model_unit'];offset=(np.array(geo['candidate_A_center_model_units'])-np.array(fit['raw_center_for_observation_only']))*s
 beforepath=P/'outputs/scale_then_axis_v1/local_geometry/plus_before/mesh.npz';afterpath=P/'outputs/scale_then_axis_v1/local_geometry/plus_bore_candidate/mesh.npz';oldbefore=load(beforepath);oldafter=load(afterpath)
 for p in [beforepath,afterpath,P/'outputs/scale_then_axis_v1/local_geometry/result.json',P/'reports/experiment_summary/summary.csv',ROOT/'outputs/roi_surface_v1/regions.json',ROOT/'outputs/regional_interface_check_v1/checks.json',ROOT/'reports/regional_interface_check_v1/metrics.json']:source(p)
 for name,m in [('case_053_before_B',oldbefore),('case_053_after_B',oldafter)]:
  mm=m.copy();mm.apply_scale(.001);mm.export(out/'models'/(name+'.glb'));reload=trimesh.load(out/'models'/(name+'.glb'),force='mesh',process=False);assert reload.is_volume and np.allclose(reload.extents,m.extents*.001,rtol=1e-5,atol=1e-7)
 for r in regions['records']:
  p=Path(r['display_model']);source(p);shutil.copy2(p,out/'models'/('case_002_'+r['id']+'_target_region.glb'))
 axis=np.array([1.,0,0]);z=oldafter.vertices@axis;c={'axis':axis.tolist(),'origin_mm':[0,0,0],'wall_intervals_mm':[[float(z.min()),float(z.max())]]};oldmeas=radial_check(oldafter,c,B['radius_mm']);oldnom=read_json(P/'reports/experiment_summary/summary.json') if (P/'reports/experiment_summary/summary.json').exists() else None
 # Read historical GT diameter from the already-published score table; never use it to choose a region.
 with (P/'reports/experiment_summary/summary.csv').open(encoding='utf-8-sig') as f:history=list(csv.DictReader(f))
 gtold=float(next(r for r in history if r['版本']=='GT：真实A')['孔径_mm']);rows=[{'case':'case_053','variant':'local_plus_bore','before_B':'no detected central through-hole','after_B':'through-hole created under concentric-axis assumption','GT_diameter_mm':gtold,'B_diameter_mm':B['diameter_mm'],'measured_median_diameter_mm':2*oldmeas['median_radius_mm'],'diameter_absolute_error_mm':abs(2*oldmeas['median_radius_mm']-gtold),'wall_hit_fraction':oldmeas['wall_hit_fraction'],'B_edit_performed':True,'global_assembly_position_error_mm':None,'target_correspondence':'concentric-axis prior, not mask-based localization'}]
 for m in metrics['rows']:rows.append({'case':'case_002','variant':m['id'],'before_B':'hole already generated; repaired mesh used','after_B':'no cut: subtracting cannot shrink existing bore','GT_diameter_mm':m['GT_diameter_mm'],'B_diameter_mm':m['B_diameter_mm'],'measured_median_diameter_mm':m['generated_repaired_median_diameter_mm'],'diameter_absolute_error_mm':m['diameter_absolute_error_mm'],'wall_hit_fraction':m['wall_hit_fraction'],'B_edit_performed':False,'global_assembly_position_error_mm':None,'target_correspondence':'input-mask projected under retained observation hypothesis'})
 with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 save_json(out/'metrics.json',{'rows':rows,'same_diameter_measurement':'128 radial rays at each of three interior axial sections; report twice the median wall distance','comparison_scope':'two exploratory cases at different stages, not a controlled benchmark of B improvement','case002_NO_new_cut':True,'no_global_pose_claim':True})
 camera={'frame':np.eye(3).tolist(),'center_mm':[0,0,0],'span_mm':oldcam['span_mm'],'resolution':768};oldviews=[]
 for m in [oldbefore,oldafter]:
  q=(m.vertices@D+offset)@Robs.T;q[:,:2]+=fit['best']['observation_xy_mm'];im=render(q,m.faces,camera)[0];oldviews.append(Image.fromarray(im))
 imgs=[[Image.open(P/'inputs/A_occluded.png'),Image.open(P/'outputs/mm/A_completed.png'),*oldviews],[Image.open(ROOT/'inputs/A_occluded.png'),Image.open(ROOT/'outputs/mm/A_completed.png'),Image.open(ROOT/'reports/roi_surface_v1/hypothesis_04_plain.png'),Image.open(ROOT/'reports/roi_surface_v1/hypothesis_04_observation.png')]]
 labels=[['case_053: observed','MM completion','3D before B: no hole','B cut: through-hole'],['case_002: observed','MM completion','3D: hole already present','ROI labeled; no B cut']];sheet=Image.new('RGB',(1680,960),(248,250,252));draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
 for i,row in enumerate(imgs):
  for j,img in enumerate(row):sheet.paste(img.convert('RGB').resize((400,400),Image.Resampling.LANCZOS),(j*420+10,i*480+50));draw.text((j*420+10,i*480+15),labels[i][j],font=font,fill=(20,30,40))
 draw.text((12,935),'Each row uses its own input view and scale. case_002 hypothesis_04 shown; hypothesis_05 retained.',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17),fill=(40,50,60));sheet.save(out/'comparison.jpg',quality=94)
 shutil.copy2(ROOT/'reports/roi_surface_v1/comparison.jpg',out/'images/case_002_region_hypotheses.jpg');shutil.copy2(ROOT/'reports/roi_tracking_v1/flow.jpg',out/'images/case_002_roi_flow.jpg')
 table='\n'.join(f"| {r['case']} / {r['variant']} | {r['GT_diameter_mm']:.3f} | {r['B_diameter_mm']:.3f} | {r['measured_median_diameter_mm']:.3f} | {r['diameter_absolute_error_mm']:.3f} | {'是' if r['B_edit_performed'] else '否'} |" for r in rows)
 text=f'''# case_053 与 case_002 对照

**case_002 的输入目标区域已对应到三维局部表面；区域内有孔，但孔略大于 B，当前不适合继续用减材开孔。** 两个样例和模型已放在本目录。

![两例流程对照](comparison.jpg)

- **case_053**：之前完成的圆盘例。三维生成后中心没有可靠通孔，在同心轴假设下按 B 开孔，得到局部通孔。这里沿用最终统一尺度版本，不用更早的图片装配定位或径向扩大结果。
- **case_002**：先固定遮挡掩码，并沿 MM、TRELLIS 输入保留；本次复用已有观察拟合，把掩码投到修复后的网格上。没有新搜索，也没有重跑生成。绿色表示待检查区域，包含孔周边，不是精确真实孔壁标签。

| 样例 / 版本 | GT 孔径 mm | B 轴径 mm | 实测孔径 mm | 孔径误差 mm | 执行 B 切削 |
|---|---:|---:|---:|---:|---|
{table}

孔径统一按三个内部截面、每截面 128 条径向射线测量，取半径中位数的两倍。三组的这些孔壁采样都命中；这不等于证明所有孔壁细节准确。case_002 的两种对应都落在图片指定区域，均只检测到一个局部孔，但近似对称外形仍留下两种模型对应；没有根据 GT 选胜者。图中只为展示采用 hypothesis_04，另一个也保留。

case_002 的孔径约 6.13–6.14 mm，而 B 为 6.00 mm。原始生成网格局部射线测量就约为 6.13 mm，实体修复引入的中位孔径变化约 −0.008 至 +0.011 mm；这些是局部诊断，不把原开口网格当成可靠实体。**按 B 做差集只能去掉材料，不能把已有的大孔缩小，因此本轮没有制造一个“修正后更好”的结果。** 本例说明目标区域能传到三维并限制检查范围，但尚不能证明 B 改善了隐藏接口。

这是两个探索样例的阶段性对照，不是统一条件下的算法性能比较。两例都不据此宣称真实装配位置已解决；case_002 未计算孔位误差，也未把观察姿态用作装配姿态。GT 孔径只在决定不切削并冻结结果后用于评分。

## 模型与图片

- [case_053 开孔前](models/case_053_before_B.glb) · [开孔后](models/case_053_after_B.glb)
- [case_002 绿色目标区域，假设04](models/case_002_hypothesis_04_target_region.glb) · [假设05](models/case_002_hypothesis_05_target_region.glb)
- [case_002 两种区域对应图](images/case_002_region_hypotheses.jpg) · [输入区域传递图](images/case_002_roi_flow.jpg)
- [可编辑数据表](metrics.csv)

本目录 GLB 单位统一为米；case_002 保留完整修复网格，文件约百 MB，载入可能较慢。标色不改变几何。原始模型、失败结果、MM/PAct/JoinABLe 项目均未修改。
'''
 (out/'README.md').write_text(text);save_json(out/'sources.json',{'source_hashes':sources,'case002_prediction_frozen_sha256':digest(ROOT/'outputs/regional_interface_check_v1/frozen_final.json'),'case002_surface_regions_frozen_sha256':digest(ROOT/'outputs/roi_surface_v1/frozen_regions.json'),'no_source_geometry_modified':True,'new_GPU_or_model_inference':False})
 for rel,h in sources.items():assert digest(P/rel)==h
 save_json(out/'manifest.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}});print('DELIVERED',out,flush=True)
if __name__=='__main__':main()
