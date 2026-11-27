"""Compare one RGB-only control with untouched original generation; never read GT."""
from common import *
from geometry import render,unit
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
import numpy as np
OUT=ROOT/'outputs/rgb_only_control_v1';REP=ROOT/'reports/rgb_only_control_v1'
def main():
 isolate_prediction(block_b=True);gen=read_json(OUT/'generation.json');assert gen['status']=='success';protocol=read_json(OUT/'protocol.json');rows=[];mesh_data={}
 for name in ['decoded_before_native_cleanup.npz','raw.npz']:
  baseline=np.load(ROOT/'outputs/G4'/name);control=np.load(OUT/name);v0=baseline['vertices'];v1=control['vertices'];f0=baseline['faces'];f1=control['faces'];samev=np.array_equal(v0,v1);samef=np.array_equal(f0,f1);row={'stage':name,'baseline_vertices':len(v0),'control_vertices':len(v1),'baseline_faces':len(f0),'control_faces':len(f1),'vertex_arrays_identical':samev,'face_arrays_identical':samef,'baseline_extents_native':np.ptp(v0,axis=0).tolist(),'control_extents_native':np.ptp(v1,axis=0).tolist(),'baseline_sha256_unchanged':digest(ROOT/'outputs/G4'/name)==protocol['baseline_mesh_sha256'][name]}
  if v0.shape==v1.shape:row['max_vertex_component_difference_native']=float(np.max(abs(v0-v1)))
  if not samev:
   rng=np.random.default_rng(42);d01=cKDTree(v1).query(v0[rng.choice(len(v0),min(30000,len(v0)),replace=False)])[0];d10=cKDTree(v0).query(v1[rng.choice(len(v1),min(30000,len(v1)),replace=False)])[0];row['sampled_bidirectional_vertex_distance_p95_native']=float(np.percentile(np.r_[d01,d10],95))
  rows.append(row)
  if name=='raw.npz':mesh_data={'old':(v0,f0),'new':(v1,f1)}
 input_same=digest(ROOT/'outputs/G4/model_input.png')==digest(OUT/'model_input.png');equal=all(r['vertex_arrays_identical'] and r['face_arrays_identical'] for r in rows);assert all(r['baseline_sha256_unchanged'] for r in rows)
 report={'input_RGB_identical':input_same,'baseline_extra_ROI_condition':False,'control_extra_ROI_condition':False,'control_ROI_tracking_imported':read_json(OUT/'condition_inputs.json')['ROI_module_imported'],'meshes_identical_at_both_stages':equal,'records':rows,'GT_used':False,'conclusion':'no injected-mask-feature effect: original and independent RGB-only rerun are exactly equal' if equal else 'neither run used ROI features; any rerun difference cannot be attributed to removing a feature that was never supplied'};save_json(REP/'comparison.json',report)
 # Fixed camera for both meshes; view selection is not an experiment parameter or geometry edit.
 C=np.array([[-1.,0,0],[0,0,-1],[0,-1,0]]);e1,e2,n=C.T;n=unit(n+.25*e1+.17*e2);u=unit(e1-n*(e1@n));C=np.column_stack([u,np.cross(n,u),n]);v=mesh_data['old'][0];q=v@C;center=C@((q.min(0)+q.max(0))/2);span=float(max(np.ptp(q[:,:2],axis=0))*1.16);camera={'frame':C,'center_mm':center,'span_mm':span,'resolution':512};sheet=Image.new('RGB',(1536,570),'white');d=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19);sheet.paste(Image.open(OUT/'model_input.png').resize((512,512)),(0,42));d.text((12,12),'Identical RGB input',font=font,fill='black')
 for k,(key,label) in enumerate([('old','Original generated mesh'),('new','RGB-only rerun: no ROI calls')],1):
  verts,faces=mesh_data[key];im,_,_=render(verts,faces,camera);sheet.paste(Image.fromarray(im),(k*512,42));d.text((k*512+12,12),label,font=font,fill='black')
 sheet.save(REP/'comparison.jpg',quality=94)
 text='''# case_061：不加掩码特征的对照

'''+('**独立复跑完成，输出与原始生成逐顶点、逐面一致。去掉区域追踪调用没有改善形状。**\n' if equal else '**独立复跑完成，详见数值对比；两次都没有注入区域掩码特征，不能将差异归因于取消特征。**\n')+'''
## 核查结论

原 case_061 的 TRELLIS 推理只接收 RGB 图片。目标掩码原本仅保存为后续定位的旁路记录，没有拼进图像特征、采样条件或网络输入。此前 case_002 的注意力追踪试验也没有在本例启用。

Alpha 用于去掉背景并生成黑背景RGB，它不是额外特征通道。本次保持这张RGB逐像素不变，因此没有测试“取消去背景/改成白背景”这一不同问题。

## 对照怎么做

- 独立入口只读取原先保存的RGB图片，禁止读取遮挡掩码、MM RGBA和ROI记录。
- 不导入或调用区域追踪，不启用注意力钩子。
- 使用相同权重、种子42、1024分辨率和原采样参数；仍用GPU4（A100 40GB）。
- 没有重跑MM，也没有执行实体修复、开孔或装配。

| 检查 | 结果 |
|---|---|
'''+f'| RGB输入字节相同 | {input_same} |\n'+f'| 清理前解码网格逐点逐面相同 | {rows[0]["vertex_arrays_identical"] and rows[0]["face_arrays_identical"]} |\n'+f'| 原生填洞后网格逐点逐面相同 | {rows[1]["vertex_arrays_identical"] and rows[1]["face_arrays_identical"]} |\n'+f'| 新网格顶点 / 三角面 | {rows[1]["control_vertices"]:,} / {rows[1]["control_faces"]:,} |\n'+'''
![左：实际输入；中：原始生成；右：移除区域追踪调用后的独立复跑](comparison.jpg)

这次可以排除“额外区域掩码特征导致本例变形”这一解释。为什么模型没有保留好厚度、棱边和轮廓，仍需要其他对照定位，不能凭这次实验直接断言具体原因。

'''+f'- [新生成的原始GLB（模型原生单位，未修复）]({OUT/"raw.glb"})\n'+f'- [数值对比记录]({REP/"comparison.json"})\n'
 (REP/'README.md').write_text(text);save_json(OUT/'frozen.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='frozen.json'}});print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
