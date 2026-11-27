from pathlib import Path
import json,csv,hashlib
E=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def fmt(x):return '未确定' if x is None else (f'{x:.4f}' if isinstance(x,float) else str(x))
rows=[];parts=[]
for case,kind in [('case_002','非圆单壁通孔'),('case_066','双壁同轴孔')]:
 r=E/case;mp=r/'reports/metrics.json';mm=r/'outputs/mm/status.json';g=r/'outputs/G4/generation.json';clean=r/'outputs/official_geometry_standard/G4/processing.json'
 record={'sample':case,'type':kind,'MM':read(mm)['status'] if mm.exists() else '未完成','TRELLIS':read(g)['status'] if g.exists() else '未完成','valid_solid':read(clean)['is_volume'] if clean.exists() and 'is_volume' in read(clean) else None,'candidate_count':None,'edited_count':None,'target_identified':False,'global_assembly_error_mm':None,'observation_IoU':None,'MM_visible_MAE':None,'visible_alignment_reliable':None,'outcome':'未完成'}
 if mp.exists():
  m=read(mp);p=read(r/'outputs/interfaces/prediction.json');record.update(candidate_count=len(p['candidates']),edited_count=len(p['edited_candidates']),observation_IoU=m['scale_observation_IoU'],MM_visible_MAE=m['MM_visible_pixel_MAE'],visible_alignment_reliable=m['visible_surface_alignment']['reliable_for_interface_metrics'],outcome=m['status'])
  parts += [f'### {case}：{kind}', '',f"结果状态：`{m['status']}`。局部圆柱候选 {len(p['candidates'])} 个，完成切削的假设 {len(p['edited_candidates'])} 个。未依据 GT 选取主候选。",'',f"MM 原可见像素平均变化为 {m['MM_visible_pixel_MAE']:.3f}/255；尺度拟合的可见轮廓 IoU 为 {m['scale_observation_IoU']:.4f}，这不是最终装配精度。",'',f"可见表面刚性评分对齐是否足以报告接口误差：{'是' if m['visible_surface_alignment']['reliable_for_interface_metrics'] else '否；存在歧义或残差过大，相关误差留空'}。",'']
  for c in p['candidates']:parts.append(f"- `{c['id']}`：{c['status']}；支撑壁段 {c['wall_count']}；拟合孔径 {2*c['fitted_radius_mm']:.3f} mm。"+(f"原因：{c['reason']}。" if 'reason' in c else ''))
  if not p['candidates']:parts+=['未找到满足圆柱内壁证据要求的候选，因此未在整体中心强行开孔。']
  parts += ['',f'![同视角对照]({case}/reports/comparison.jpg)', '',f'[全部候选指标]({case}/reports/candidate_metrics.csv) · [生成 A 模型]({case}/outputs/interfaces/A_uncut.glb)', '']
  for cid in p['edited_candidates']:parts.append(f'[{cid} 编辑假设]({case}/outputs/interfaces/{cid}.glb)')
 rows.append(record)
with (E/'reports/summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# 两类零件的隐藏接口恢复实验','', '**目的：检验局部接口规则能否从圆盘推广到非圆单壁与双壁结构。本轮为两对探索实验，仅 G4，不训练。**','', 'A 的接口区域被遮挡，B 是完整且有真实尺寸的 CAD。每对只做一次 MM 补全、一次 TRELLIS.2 生成；默认种子 42。生成后使用官方非重网格清理分支，再从有标定的图片估统一尺度。图片的观察姿态不传入接口修正。','', '| 样例 | 类型 | MM | 三维生成 | 有效实体 | 局部候选 | 切削假设 | 当前结果 |','|---|---|---|---|---|---|---|---|']
for r in rows:lines.append('| '+' | '.join(fmt(r[k]) for k in ['sample','type','MM','TRELLIS','valid_solid','candidate_count','edited_count','outcome'])+' |')
lines+=['','## 怎样理解这次规则','','- **共用规则**：从局部面法向提出轴方向，再寻找向孔内的径向法向和圆柱内壁证据；B 提供切削半径。没有证据时不默认整体中心就是孔中心。','- **单壁规则**：候选内壁沿轴只有一段。','- **双壁规则**：同一轴线上存在两段分离的内壁；圆柱切削只去除已有材料，不填补两壁之间的空隙。','- **适用边界**：当前实现依赖生成 A 留下孔壁或较完整圆柱证据。若完全补成实心，局部平面只能提示方向，不能确定孔中心；本轮会返回未解决。尚未实现利用孔阵列对称性补出一个完全消失的孔。','- **目标身份**：多个孔都可能匹配 B。当前不将任意匹配孔宣布为被遮挡的目标接口；保留所有候选，不用 GT 选赢家。','','## 结果与图像','']+parts+['','## 评分和结论边界','','原始真值只用于构造观测和独立评分。预测结果先保存哈希，再由另一个进程读取真值；评分后重新核验预测文件未改变。局部评分只用遮挡区外实际可见的表面点做刚性对齐，不用隐藏孔壁、不重新估尺度。对齐不稳定时留空接口位置误差。','','孔径接近 B 是切削构造的结果，不能单独算成功；还要看孔位、孔壁、支撑结构及可见表面是否保留。完整装配位置未确定，所有全局装配误差留空。GLB 可以单独查看，它仅表示几何；本轮不生成运动仿真或 URDF。','','这两对用于探索规则，不能证明广泛适用。下一步取决于失败环节：主体丢失优先改生成，孔完全消失优先增加可解释的局部定位证据，多个孔难以区分则需要目标接口指认信息。规则稳定后再冻结，使用新的零件独立验证。','','[汇总 CSV](reports/summary.csv) · [第一版规则](RULES.md) · [运行记录](reports/run_results.json)','']
(E/'REPORT.md').write_text('\n'.join(lines))
(E/'RULES.md').write_text('''# 第一版接口规则与边界

| 规则 | 所需证据 | 能确定什么 | 应返回无法确定的情况 |
|---|---|---|---|
| 局部圆柱内壁 | 向内的径向面法向、至少240度角覆盖、径向残差不超过半径8% | 候选孔轴与局部孔中心 | 孔被补平、内壁破碎、仅有平面 |
| 单壁通孔 | 一段连续轴向圆柱支撑 | 一处候选孔壁 | 无法确认候选与被遮挡接口的对应 |
| 双壁同轴孔 | 同一圆柱轴上的两段分离支撑 | 共享孔轴、两个局部壁段 | 双壁被生成成一块实心体或缺失一壁 |
| B半径切削 | 完整B配合轴段、有效A实体、候选中心与轴 | 零间隙假设下扩大/贯通候选孔 | 原孔过大、非有效实体、无孔位证据 |
| 多候选保留 | 多个接口均满足几何要求 | 输出合理候选集 | 不允许根据GT选择主候选 |

规则只返回有证据支持的部分。接触轴肩不是默认规则；局部接口恢复不等于完整装配定位。

本轮圆柱检测阈值在评分前固定，合成检查覆盖偏心孔、双壁同轴孔和无孔实心体。两对真实生成样例仍属于规则开发集。
''')
print(E/'REPORT.md')
if all((E/c/'reports/scoring_complete.json').exists() for c in ['case_002','case_066']):
 hashes={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (E/'scripts').glob('*.py')};(E/'reports/script_hashes.json').write_text(json.dumps(hashes,indent=2))
