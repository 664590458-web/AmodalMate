"""Human-readable revision outcome after all predictions and scoring are frozen."""
from pathlib import Path
import os,json,hashlib,csv
E=Path(__file__).resolve().parents[1];os.environ['NUMBA_CACHE_DIR']=str(E/'cache/B_display_numba')
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from geometry import render,unit

def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 rep=E/'reports/rule_revision_v1';root=E/'case_015';out=root/'outputs/rule_revision_v1';pred=read(out/'prediction.json');c=pred['candidates'][0];tf=read(out/'geometry_transfer_missing.json');raw=np.load(tf['source_mesh']);before=raw['vertices']*tf['scale_mm_per_model_unit'];edited=np.load(out/c['id']/'mesh_mm.npz');a=unit(c['support']['axis']);u=-unit(np.array([1,0,0])-a*a[0]);v=np.cross(a,u);C=np.column_stack([u,v,a]);cam={'frame':C,'center_mm':c['support']['origin_mm'],'span_mm':32,'resolution':420}
 b=Image.fromarray(render(before,raw['faces'],cam)[0]);after=Image.fromarray(render(edited['vertices'],edited['faces'],cam)[0]);land=read(out/'image_landmarks.json')['candidates'][0];cx,cy=land['center_px'];box=(int(cx-85),int(cy-85),int(cx+85),int(cy+85));imgs=[Image.open(root/'inputs/A_occluded.png').crop(box).resize((420,420)),Image.open(out/'image_landmark.png').crop(box).resize((420,420)),b,after];titles=['遮挡输入：目标孔不可见','可见圆弧与边缘：定位假设','生成圆头：没有孔','按 B 开孔：尚未通过验收'];sheet=Image.new('RGB',(1680,515),'white');d=ImageDraw.Draw(sheet);cn=ImageFont.truetype('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',23);latin=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23)
 def text(x,y,s):
  for ch in s:
   f=latin if ord(ch)<256 else cn;d.text((x,y),ch,font=f,fill='#233145');x+=f.getlength(ch)
 for i,(title,im) in enumerate(zip(titles,imgs)):text(i*420+12,15,title);sheet.paste(im,(i*420,55))
 text(15,485,'case_015：前两列为输入视角，后两列沿候选孔轴观察；同心开孔是假设，非真实孔位已确定。');sheet.save(rep/'case_015_new_rule.png')
 rows=[]
 states={'case_015':('孔缺失，圆头支撑仍在','圆弧＋相切边 → 局部外圆柱轴 → 同心孔假设 → 按B开孔','生成1个5 mm新孔候选；全部区域范围检查未通过'), 'case_021':('双耳支撑结构未恢复','要求两个分离支撑壁共轴；支撑缺失不能只靠开孔','未找到双壁孔轴；保留原结果，不开孔'), 'case_061':('孔缺失，局部定位证据不足','需要可解释的局部中心和轴向；不取整件中心或掩码中心','没有通过圆弧/相切边证据检查，不开孔')}
 for case,(state,rule,result) in states.items():
  r=E/case;o=r/'outputs/rule_revision_v1';p=read(o/'prediction.json');s=read(r/'reports/rule_revision_v1/score.json');sp=read(r/'reports/rule_revision_v1/spatial_validation.json');frozen=read(o/'frozen_prediction.json')
  for name,h in frozen['files'].items():assert hashlib.sha256((o/name).read_bytes()).hexdigest()==h
  row={'case':case,'target_state':state,'rule':rule,'result':result,'edited_candidates':sum(x['status'].startswith('drilled') for x in p['candidates']),'spatially_accepted_candidates':sum(x['local_spatial_accepted'] for x in sp['records']),'scores':s['rows'],'new_generation':False,'global_assembly_solved':False};rows.append(row)
 save(rep/'summary.json',{'rows':rows,'stage':'completed','rules_are_exploratory':True,'original_MM_TRELLIS_unchanged':True})
 with (rep/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 checks=read(root/'reports/rule_revision_v1/spatial_validation.json')['records'][0]['checks'];score=read(root/'reports/rule_revision_v1/score.json')['rows'][0];align=read(root/'reports/rule_revision_v1/visible_alignment.json');bad=sum(x['outside_depth_changed_pixels']>0 or x['outside_silhouette_changed_pixels']>0 for x in checks)
 report='''# 按接口状态重新执行规则

**本次复用原来的MM和TRELLIS结果，只重做接口后处理。015已进入“没有孔时开新孔”的分支，得到一个候选，但仍未通过验收；021、061按各自缺少的证据停止。旧批次结果完整保留。**

规则现在先分“接口结构”，再分“生成后的状态”：

| 生成后的状态 | 处理规则 |
|---|---|
| 孔还在，孔径不对 | 沿用已有孔壁定位，按B缩孔或扩孔；原case_002属于这一类，本轮未重跑。 |
| 孔消失，但局部圆头/凸台仍在 | 从可见外圆弧、相切边和三维外圆柱支撑提出孔轴；明确采用“孔与圆头同心”假设，再按B开孔。 |
| 孔消失，也没有可靠中心或轴向证据 | 记录定位未解决，不自动在整件中心或掩码中心开孔。 |
| 双壁结构 | 孔还在时修两个孔；孔消失时也必须先找到两片分离支撑壁及共同轴线；耳部缺失不能靠挖孔恢复。 |

| 样例 | 当前状态 | 本轮结果 |
|---|---|---|
'''
 for row in rows:report+=f"| {row['case']} | {row['target_state']} | {row['result']} |\n"
 report+='\n![015新规则对照](case_015_new_rule.png)\n\n'
 report+='**015具体如何做：**用原始可见轮廓拟合圆弧和两侧相切边，得到局部圆头候选；在生成网格的对应邻域拟合外圆柱面，并用附近壁面法向排除不合理轴向。原整体图像匹配失败仍保留；新增的是局部结构对应假设，只调整观察平移、不改尺度，也不把观察姿态当装配姿态。最后以该局部外圆柱中心轴为假设孔轴，按B的5 mm直径切削，切削长度由生成支撑壁决定。未读取A的隐藏孔位。\n\n'
 report+=f"**015为什么仍不合格：**新孔可贯穿，384条孔壁检测射线均命中，导出网格封闭且无非流形边。但{len(checks)}个保留的局部观察假设均有切削体超出原掩码投影范围，其中{bad}个还改变了遮挡区外的可见表面。因此只保留诊断候选，不进入装配。\n\n"
 report+=f"冻结预测后，使用可见外表面做刚性评分对齐（不缩放、不使用隐藏孔壁）：孔轴方向误差约{score['axis_error_deg']:.2f}°，孔轴线位置偏差约{score['local_axis_offset_mm']:.2f} mm。可见表面评分对齐的95分位距离为{align['best']['p95_mm']:.2f} mm，位置数值仅作诊断。孔径误差为0是按B切削的构造结果，不能代表接口恢复成功；本轮没有确定全局装配位置。\n\n"
 report+=f"[015开孔候选GLB（未通过验收）]({root}/outputs/rule_revision_v1/axis_00/A_drilled_candidate.glb)；[原观察视角下的修改范围]({root}/reports/rule_revision_v1/axis_00_edit_comparison.jpg)。\n\n"
 report+='新规则通过5项解析几何检查：单壁开新孔、双壁开同轴孔且保留间隙、缺壁拒绝、平板不冒充圆形支撑、无孔圆柱支撑找轴。它们是代码正确性检查，不是实际样例成功率。\n\n**结论：**规则缺口已补上，015不再因为“找不到已有孔壁”就直接停止；但圆头同心假设、尺度和局部对应仍不足以精确恢复真实孔位。061缺少定位证据，021缺少支撑结构，不能与015归为同一种失败。当前规则由这批样例探索得到，尚未在新样例上验证推广能力。\n'
 (rep/'README.md').write_text(report)
 save(rep/'artifact_verification.json',{'prediction_hashes_unchanged_after_scoring':True,'scripts_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (E/'scripts').glob('*revision*.py')},'protocol_sha256':hashlib.sha256((rep/'protocol.json').read_bytes()).hexdigest()})
 print(json.dumps(rows,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
