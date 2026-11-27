"""Package accepted local resize results; GT read only after prediction freeze."""
from common import *
import csv,shutil

def main():
 out=ROOT/'outputs/regional_bore_resize_v3';rep=ROOT/'reports/regional_bore_resize_v3'
 pred=read_json(out/'prediction.json');valid=read_json(rep/'validation.json');assert valid['passed']
 for n,h in read_json(out/'frozen_prediction.json')['files'].items():assert digest(out/n)==h
 exports={r['id']:r for r in read_json(out/'portable_exports.json')['records']}
 for r in exports.values():assert digest(r['path'])==r['sha256']
 # Ground-truth diameter below is evaluation only, after all predictions/checks froze.
 previous=read_json(PROJECT/'reports/case_053_case_002_comparison_v1/metrics.json')['rows']
 gt={r['variant']:r['GT_diameter_mm'] for r in previous if r['case']=='case_002'}
 rows=[dict(previous[0])]
 for p in pred['rows']:
  hid=p['id'];diam=2*p['after']['median_radius_mm'];rows.append({'case':'case_002','variant':hid,'before_diameter_mm':2*p['before']['median_radius_mm'],'B_diameter_mm':p['target_diameter_mm'],'after_diameter_mm':diam,'GT_diameter_mm':gt[hid],'diameter_absolute_error_mm':abs(diam-gt[hid]),'wall_hit_fraction':p['after']['wall_hit_fraction'],'through_rays_clear':p['through_rays_clear'],'added_volume_mm3':p['added_volume_mm3'],'removed_volume_mm3':p['removed_volume_mm3'],'global_assembly_position_error_mm':None,'model':exports[hid]['path']})
 save_json(rep/'metrics.json',{'rows':rows,'diameter_matches_B_by_construction':True,'unique_correspondence_proven':False,'old_case053_not_rerun':True})
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(rep/'metrics.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 text='''# case_002：按完整 B 缩小已生成的孔

这次 MM 补全图和生成的三维 A 已经有孔，因此需要修正孔径。我们保持已有孔轴线和中心，在孔内壁补一圈材料，再按 B 的轴径把内壁修成圆柱面；没有整体缩放 A，也没有重新生成。

| 对应假设 | 修正前孔径 | B 轴径 | 修正后孔径 |
|---|---:|---:|---:|
'''
 for r in rows[1:]:text+=f"| {r['variant']} | {r['before_diameter_mm']:.3f} mm | {r['B_diameter_mm']:.3f} mm | {r['after_diameter_mm']:.3f} mm |\n"
 text+='''
两个对应假设分别输出一个模型，不能理解为同时修了两个孔。原始单视图仍不足以消除近对称位置的对应歧义。

**检查结果：** 两个模型的孔壁采样均完整，33 条轴向测试射线全部贯通；网格及最终 GLB 均无边界边、非流形边和零面积三角面。修正区域投影在原遮挡掩码内；在固定原观察视角下，掩码外轮廓不变，深度变化小于 0.001 mm。A 的包围尺寸在数值精度内保持不变。这是当前视角及局部几何检查，不代表所有视角的真实性已验证。

**与 case_053 的区别：** case_053 原来缺孔，用减材形成孔；case_002 已有孔但偏大，用局部补材缩孔。两者均属于生成后的几何编辑。

**结论边界：** 本轮沿用零间隙设定，直接把目标孔径定为 B 轴径。孔径达到 6 mm 是编辑规则的构造结果，不能单凭这个数字证明真实隐藏界面已恢复。孔中心没有重新优化，完整装配位置仍未确定。平整孔口由生成 A 的局部前后表面延伸得到，未读取隐藏 A 真值。

![同视角缩孔对照](comparison.jpg)

'''
 for hid,r in exports.items():text+=f"- [{hid}：可单独打开的 GLB]({r['path']})\n"
 text+='\n[机器可读指标](metrics.csv)；验证细节见 validation.json。前两次中止记录保留在日志中；最终使用 float64 网格计算，GLB 精度转换另行校验。\n'
 (rep/'README.md').write_text(text)
 dest=PROJECT/'reports/case_053_case_002_comparison_v2';dest.mkdir(exist_ok=True)
 for name in ['comparison.jpg','metrics.json','metrics.csv','validation.json','README.md']:shutil.copy2(rep/name,dest/name)
 with open(dest/'README.md','a') as f:f.write('\n[case_053 原模型与原对照图](../case_053_case_002_comparison_v1/README.md)。本次不重跑 case_053；其旧射线检测覆盖率为 88.3%，不沿用为本次“孔壁采样完整”的证据。\n')
 save_json(out/'accepted_result.json',{'status':'accepted_conditional_local_bore_resize','prediction':str(out/'frozen_prediction.json'),'validation':str(rep/'validation.json'),'portable_exports':str(out/'portable_exports.json'),'report':str(rep/'README.md'),'GT_not_used_for_edit':True,'unique_correspondence_proven':False,'assembly_pose_solved':False})
 for file in [PROJECT/'reports/current_pipeline_status.json',PROJECT/'protocols/current_pipeline.json']:
  state=read_json(file);state.update(status='case002_conditional_additive_bore_resize_complete',comparison_report=str(dest/'README.md'),latest_postprocess_report=str(rep/'README.md'),B_edit_method='local_addition_and_B_radius_reaming',assembly_pose_solved=False,unique_correspondence_proven=False)
  if 'cases' in state:
   for c in state['cases']:
    if c['case']=='case_002':c.update(B_edit_performed=True,valid_corrected_models=2,experiment_outcome='two_conditional_existing_bore_resize_results')
   state['unresolved']=['unique observation-to-model correspondence','global assembly pose','true clearance and hidden geometry not established by forcing diameter'];state['latest_postprocess']='case002_regional_bore_resize_v3';state['latest_postprocess_outcome']='two_conditional_local_resizes_validated'
  else:state.update(additive_edit_allowed=True,regional_edit_step='experiments/interface_rules_v1/scripts/resize_regional_bore.py')
  save_json(file,state)
 with open(PROJECT/'AGENTS.md','a') as f:f.write('\n2026-10-18用户后续授权按B缩小已有孔：case_002已完成局部补材并按B轴径修整，输出 regional_bore_resize_v3；两种ROI对应假设均保留。正式GLB使用 A_resized_portable.glb，原精度退化导出仅保留作诊断。不得再将“补材超出范围”作为当前约束；仍禁止GT选孔、观察姿态作装配姿态、全局找孔。结果与局限见 reports/case_053_case_002_comparison_v2/README.md。\n')
 save_json(rep/'reproducibility.json',{'scripts_sha256':{str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('resize_regional_bore.py'),Path(__file__).with_name('export_resized_glb.py'),Path(__file__).with_name('validate_bore_resize.py')]},'prediction_frozen_sha256':digest(out/'frozen_prediction.json'),'portable_exports_sha256':digest(out/'portable_exports.json'),'validation_sha256':digest(rep/'validation.json'),'CPU_only':True})
 print(str(rep/'README.md'))
if __name__=='__main__':main()
