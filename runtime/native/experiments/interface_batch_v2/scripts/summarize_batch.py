"""Final batch summary. Ground truth is read here only, after each prediction stops/freezes."""
from pathlib import Path
import json,csv,hashlib,sys
import numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont
E=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 gpu={r['case']:r for r in read(E/'reports/run_results.json')};cpu={r['case']:r for r in read(E/'reports/cpu_results.json')};protocol=read(E/'protocol.json');rows=[];sheet=Image.new('RGB',(1600,430*3),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
 for i,(case,desc) in enumerate(protocol['cases'].items()):
  root=E/case;row={'case':case,'structure':desc['description'],'MM':'未完成','TRELLIS':'未完成','mesh':'未检查','interface':'未检查','B_edit':'未执行','assembly':'未执行','reason':'','GT_hole_diameter_mm':None,'B_diameter_mm':None,'predicted_hole_diameters_mm':[],'GT_diameter_errors_mm':[],'global_assembly_error_mm':None};gen=root/'outputs/G4/generation.json';mm=root/'outputs/mm/status.json';gg=root/'reports/geometry_check/validation.json';predfile=root/'outputs/regional_edit/prediction.json';ass=root/'outputs/assembly/results.json';scale=root/'outputs/scale_then_axis_v1/observation/scale_only.json'
  if mm.exists():row['MM']=read(mm)['status'];row['MM_visible_pixel_MAE_0_255']=read(mm).get('visible_pixel_MAE')
  if gen.exists():row['TRELLIS']=read(gen)['status'];row['generation_seconds']=read(gen).get('generation_seconds');row['peak_allocated_GiB']=read(gen).get('peak_allocated_GiB')
  if gg.exists():row['mesh']='通过整体检查' if read(gg)['accepted_for_local_candidate_checks'] else '修复后未通过保形检查'
  if predfile.exists():
   pred=read(predfile);row['interface']='有条件候选' if pred['candidates'] else '未获得可靠局部孔轴';row['supported_axes']=len(pred['candidates']);row['valid_edit_candidates']=sum(c['status'].startswith('edited_') for c in pred['candidates']);row['B_edit']=(str(row['valid_edit_candidates'])+'个候选待验证') if row['valid_edit_candidates'] else '未执行';row['reason']='; '.join(c.get('reason','') for c in pred['candidates'] if c.get('reason'))
   for c in pred['candidates']:
    for w in c.get('wall_checks',[]):row['predicted_hole_diameters_mm'].append(2*w['after']['median_radius_mm'])
  elif cpu[case].get('status')=='stopped_geometry_check_failed':row['reason']='网格修复改变了生成结构或拓扑未通过，按规则停止后续编辑'
  else:row['reason']=cpu[case].get('error',gpu[case].get('error',''))
  if ass.exists():
   a=read(ass);accepted=[r for r in a['records'] if r['accepted_spatial']];tests=[t for r in accepted for t in r['assembly_tests']];ok=[t for t in tests if t['position_feasible_with_0_001mm_tolerance']];row['B_edit']=f'{len(accepted)}个候选通过空间检查' if a['records'] else '未执行';row['assembly']=f'{len(ok)}/{len(tests)}个姿态数值容差下可插合' if tests else '无可验收装配候选'
  corr=root/'outputs/correspondence/observation_only.json'
  row['observation_max_IoU']=None;row['observation_min_RGB_MAE']=None;row['retained_ROI_regions']=0
  if corr.exists():
   obs=read(corr);rr=obs['records'];row['observation_max_IoU']=max((x['visible_IoU'] for x in rr),default=None);row['observation_min_RGB_MAE']=min((x['RGB_MAE'] for x in rr),default=None);row['retained_ROI_regions']=len(obs['retained'])
   if not obs['retained']:row['reason']='生成网格与可见输入未通过既定观察一致性检查，无法可靠把二维目标掩码对应到三维区域；未进入孔轴检测和B编辑'
   elif predfile.exists() and not read(predfile)['candidates']:row['reason']='已得到观察一致的目标区域候选，但区域内未检测到符合该接口类型的可靠孔轴；未执行B编辑和装配'
  if gg.exists():
   geom=read(gg);row['boundary_edges']=geom['topology']['boundary_edges'];row['nonmanifold_edges']=geom['topology']['nonmanifold_edges'];row['repair_min_silhouette_IoU']=min(x['IoU'] for x in geom['projection_checks'])
  row['MM_visual_observation']={'case_015':'连杆和长槽保留，端部小圆孔未补出','case_021':'补全结果主要是底板，未恢复双耳及孔','case_061':'厚块主体补出，补全图中未见目标孔'}[case]
  row['mesh_visual_observation']={'case_015':'拟合观察图中长槽仍在，端部和可见轮廓存在偏差','case_021':'生成网格主要是底板，双耳未恢复','case_061':'拟合观察图中端部出现鼓包，外形存在明显偏差'}[case]
  # Scoring-only information never feeds the stages above.
  gt=read(root/'scoring_only/ground_truth.json');b=read(root/'inputs/B_fit.json');row['GT_hole_diameter_mm']=gt['diameter_mm'];row['B_diameter_mm']=2*b['radius_mm'];row['GT_diameter_errors_mm']=[abs(d-gt['diameter_mm']) for d in row['predicted_hole_diameters_mm']]
  freeze={'G4_sha256':digest(root/'outputs/G4/raw.npz') if (root/'outputs/G4/raw.npz').exists() else None,'regional_prediction_sha256':digest(predfile) if predfile.exists() else None,'scoring_date':'2026-10-18','GT_used_only_in_summary':True};save(root/'reports/final_score.json',{'summary':row,'freeze':freeze});rows.append(row);save(root/'reports/status.json',{'status':'batch_evaluation_finished','generation_status':gpu[case]['status'],'CPU_status':cpu[case]['status'],'interface':row['interface'],'B_edit':row['B_edit'],'assembly':row['assembly'],'scope':'existing G4; fixed seed42; execution failures archived; no model-quality resampling','gpu_work_running':False})
  files=[root/'scoring_only/A_complete.png',root/'inputs/A_occluded.png',root/'outputs/mm/A_completed.png',root/'reports/scale_then_axis_v1/observation/best_observation.png']
  for j,(title,p) in enumerate(zip(['GT (evaluation only)','Occluded input','MM completion','Generated A / observation'],files)):
   draw.text((j*400+10,i*430+6),case+' | '+title,font=font,fill='black')
   if p.exists():im=Image.open(p).convert('RGB');im.thumbnail((390,390));sheet.paste(im,(j*400+(400-im.width)//2,i*430+35+(390-im.height)//2))
  # Model for independent viewing, using frozen estimated scale.
  raw=root/'outputs/solid_repair_final/raw.npz'
  if not raw.exists() or (gg.exists() and not read(gg)['accepted_for_local_candidate_checks']):raw=root/'outputs/G4/raw.npz'
  if raw.exists() and scale.exists():
   x=np.load(raw);m=trimesh.Trimesh(x['vertices']*read(scale)['scale_mm_per_model_unit']*.001,x['faces'],process=False);m.export(root/'models/A_result_metres.glb');reload=trimesh.load(root/'models/A_result_metres.glb',force='mesh',process=False);save(root/'reports/model_export_check.json',{'units':'metres','watertight':bool(reload.is_watertight),'is_volume':bool(reload.is_volume),'zero_area_faces':int((reload.area_faces==0).sum()),'vertices':len(reload.vertices),'faces':len(reload.faces),'source':str(raw),'B_edited':False})
 sheet.save(E/'reports/comparison.jpg',quality=94);save(E/'reports/summary.json',{'rows':rows,'scope':'three exploratory cases, same G4 method, failures retained','case002_paused':True})
 with open(E/'reports/summary.csv','w',newline='') as f:
  keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 text='# 三种新结构的G4实验\n\n沿用原流程：遮挡A → MM补全 → TRELLIS.2生成 → 官方清理/remesh及已有实体修复 → 标定图片估尺度 → 掩码约束的局部接口定位 → B孔径修正 → 装配检查。每例一次MM，TRELLIS固定种子42；预处理/缓存导致的执行中断修复后恢复，保留失败日志，不更换种子挑结果。不采用注意力追踪。\n\n'
 text+=f"本批{len(rows)}例中，{sum(r['TRELLIS']=='success' for r in rows)}例完成三维生成。下表把生成执行与接口恢复结果分开记录。\n\n"
 text+='| 样例 | 结构 | 生成执行 | 网格检查 | 接口定位 | 装配 |\n|---|---|---|---|---|---|\n'
 for r in rows:text+=f"| {r['case']} | {r['structure']} | MM {'完成' if r['MM']=='success' else r['MM']} / 3D {'完成' if r['TRELLIS']=='success' else r['TRELLIS']} | {r['mesh']} | {r['interface']} | {r['assembly']} |\n"
 text+='\n![真值、遮挡输入、补全和三维生成](comparison.jpg)\n\n从左到右为完整A真值（仅评分展示）、遮挡输入、MM补全、生成网格的拟合观察视角。右列不是装配姿态。\n\n'
 for r in rows:
  text+=f"- **{r['case']}**：{r['MM_visual_observation']}；{r['mesh_visual_observation']}。{r['reason'] or r['interface']}。GT孔径 {r['GT_hole_diameter_mm']:.3f} mm，B轴径 {r['B_diameter_mm']:.3f} mm。"
  if (E/r['case']/'models/A_result_metres.glb').exists():text+=f"[查看生成或修复的中间模型]({E/r['case']}/models/A_result_metres.glb)。"
  text+='\n'
 text+='\n| 样例 | 观察轮廓IoU最大值↑ | 观察RGB误差最小值↓ | 保留的三维区域 | 边界边 / 非流形边 |\n|---|---:|---:|---:|---:|\n'
 for r in rows:
  fmt=lambda x: '未计算' if x is None else f'{x:.4f}'
  text+=f"| {r['case']} | {fmt(r['observation_max_IoU'])} | {fmt(r['observation_min_RGB_MAE'])} | {r['retained_ROI_regions']} | {r.get('boundary_edges','—')} / {r.get('nonmanifold_edges','—')} |\n"
 text+='\nIoU表示投影轮廓的重合程度，1为完全重合；RGB误差表示可见部分的渲染外观差异，越低越好。流程沿用门槛：同一候选需IoU≥0.97且RGB误差≤0.03；表中两项最优值可能来自不同候选。未通过表示当前方法未建立可信的区域对应，不等于证明模型里绝对没有孔。边界边、非流形边为0只说明网格拓扑通过检查，不代表真实形状恢复正确。\n'
 text+='\n模型链接用于查看生成或修复的中间网格，单位为米；它们不是装配完成模型。修复保形检查未通过时，展示原始生成网格，修复结果仍保留在outputs目录。\n'
 text+='\n本批没有可靠接口候选的样例，不填写孔径、孔位或轴向恢复误差：B轴径和GT孔径只是参照，不能代替预测误差。完整数值及阶段记录见summary.csv、summary.json和各例日志。\n'
 text+='\n未定位到可靠局部孔轴时，不在零件中心或掩码中心强行开孔。网格保形检查失败时，不把封闭网格当作有效实体。按B修正后的孔径是构造结果，不能单独证明恢复了真实接口。真实装配位置、正反面及绕轴角未识别时保留歧义；本批没有计算缺少可靠对应的全局位置误差。\n'
 (E/'reports/README.md').write_text(text);(E/'README.md').write_text('# 三种新结构的G4实验\n\n[实验结果](reports/README.md)。固定样例、参数见protocol.json；原MM、PAct、JoinABLe保持只读。\n')
 P=E.parents[1];state=read(P/'reports/current_pipeline_status.json');state.update(active_experiment='interface_batch_v2',status='new_batch_completed_with_per_case_outcomes',latest_batch_report=str(E/'reports/README.md'),gpu_work_running=False,cpu_validation_running=False,case002_special_investigation='paused_by_user');save(P/'reports/current_pipeline_status.json',state)
 print(json.dumps(rows,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
