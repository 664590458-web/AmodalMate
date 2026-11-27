"""Summarize frozen geometry-only case061 trial; no GT evaluation."""
from common import *
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def main():
 out=ROOT/'outputs/generated_support_v2';rep=ROOT/'reports/generated_support_v2';result=read_json(out/'edit_results.json');structure=read_json(out/'structure.json');checks={}
 for label,name in [('structure_frozen','frozen_structure.json'),('edits_frozen','frozen_edits.json')]:
  checks[label]=all(digest(out/k)==h for k,h in read_json(out/name)['files'].items());assert checks[label]
 checks['raw_generation_unchanged']=digest(ROOT/'outputs/G4/raw.npz')==structure['source_mesh_sha256'];checks['repaired_source_unchanged']=digest(ROOT/'outputs/solid_repair_final/raw.npz')==result['source_repaired_mesh_sha256'];assert checks['raw_generation_unchanged'] and checks['repaired_source_unchanged']
 s=result['scale_mm_per_unit'];groups=structure['groups'];positions=np.array([g['origin_native'] for g in groups])*s
 if len(groups)==2:
  a=np.array(groups[0]['axis']);d=positions[1]-positions[0];offset=float(np.linalg.norm(d-a*(d@a)))
 else:offset=None
 successful=[c for c in result['candidates'] if c['status']=='conditional_bore_geometry_passed'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22);panels=[('Before cutting',rep/'before.png')]+[(c['id']+' - conditional bore',rep/(c['id']+'.png')) for c in successful];sheet=Image.new('RGB',(640*len(panels),700),'white');draw=ImageDraw.Draw(sheet)
 for k,(label,path) in enumerate(panels):sheet.paste(Image.open(path),(640*k,48));draw.text((640*k+12,12),label,font=font,fill='black')
 sheet.save(rep/'comparison.jpg',quality=94)
 lines=['# case_061：从生成结构提出孔位并试开孔','','**本轮完成原始几何候选筛查和条件开孔，尚未确认真实目标孔位。**','','## 这次的方法','','直接读取 MM 补全后 TRELLIS 的原始网格，从外圆弧和支撑面的法向提出轴线；不读取原遮挡图或观察配准。沿每条轴取5段，检查圆弧覆盖、拟合误差、圆心漂移及半径变化。三个拟合通过筛查，归并为两组中心不同的几何假设。近似重复拟合按外圆半径的10%归并，所有原拟合参数仍保留，归并不代表孔心已精确确定。','','采用明确假设：**拟开的孔与生成外圆支撑同心。** 尺度仅使用之前冻结的统一尺度；B只提供60mm直径，不决定孔心或轴向。为执行布尔运算，切削作用于已有实体修复网格，但孔心与轴线来自修复前原始生成几何。没有重新生成或按GT选择候选。','','## 实际结果','','| 候选 | 开孔检查 | 孔径 | 穿过材料长度 | 去除体积占比 | B轴段能否跨越该长度 |','|---|---|---:|---:|---:|---|']
 for c in result['candidates']:
  if c['status']=='conditional_bore_geometry_passed':
   diameter=2*c['checks']['bore_checks'][0]['median_radius_mm'];lines.append(f"| {c['id']} | 通过几何检查 | {diameter:.3f} mm | {c['cut_material_length_mm']:.2f} mm | {c['removed_volume_fraction']*100:.2f}% | {'是' if c['B_long_enough_to_span_median_material'] else '否'} |")
  else:lines.append(f"| {c['id']} | 未通过：{c.get('reason')} | — | — | — | — |")
 if offset is not None:lines+=['',f'两组代表轴线的横向间距约 **{offset:.2f} mm**。保留两组，没有按真值或原图匹配选一个。']
 if successful:
  lines+=['','通过检查的含义：65条孔内轴向射线贯通；3个截面共384条径向射线检查孔壁；网格闭合、无边界边和非流形边，导出的GLB重新加载通过。它们是离散采样检查，不能证明整片可见表面未被破坏。','',f"B拟合轴段长约 {successful[0]['B_shaft_segment_length_mm']:.2f} mm。表中材料长度是孔周射线的中位跨度，不是GT孔深。若B比该跨度短，不能让这段轴同时跨出孔的两端；这不等同于证明它完全无法插入。"]
 lines+=['','## 结论与限制','','这次已经从“在掩码内试位置”改为“由生成三维结构提出孔轴，再实际验证能否开孔”。但外圆弧同心是假设：外形可以给出稳定轴线，并不自动证明这就是零件的配合轴。当前多个中心解释仍未排除，也未确认它们对应用户指定的目标区域。','','因此这些模型可用于观察该结构规则的效果，不能当作接口恢复成功或装配成功。全局装配姿态、孔位GT误差和可见表面保持均未验收；本轮不填写相应分数。下一步应先解决候选结构的目标身份及配合面判断，不能只因孔能开通就继续装配。','','## 文件','','![修复网格与两个条件开孔结果，固定显示视角](comparison.jpg)','']
 for c in successful:lines.append(f"- [{c['id']}：条件开孔GLB]({c['model']})")
 (rep/'README.md').write_text('\n'.join(lines)+'\n');checks.update({'geometric_bore_count':len(successful),'accepted_target_interface_count':0,'axis_offset_between_group_representatives_mm':offset});save_json(rep/'checks.json',checks)
 save_json(rep/'summary.json',{'groups':len(groups),'successful_conditional_edits':len(successful),'target_identity_solved':False,'assembly_solved':False,'axis_offset_mm':offset,'GT_used':False,'report':str(rep/'README.md')});print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
