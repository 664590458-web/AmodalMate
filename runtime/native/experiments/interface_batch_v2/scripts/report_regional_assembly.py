from common import *
from geometry import unit,basis,render
from interfaces import topology
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh,subprocess,csv
OUT=ROOT/'outputs/regional_assembly_v1';REP=ROOT/'reports/regional_assembly_v1'
def main():
 isolate_prediction();REP.mkdir(exist_ok=True)
 for n,h in read_json(OUT/'frozen_prediction.json')['files'].items():assert digest(OUT/n)==h
 data=read_json(OUT/'results.json');bf=read_json(ROOT/'inputs/B_fit.json');a=unit(bf['axis']);P=basis(a);u,v=P[:,:2].T
 B=trimesh.load(ROOT/'inputs/B_full.ply',process=False)
 front=unit(.65*a+.7*u+.3*v);right=unit(np.cross(v,front));up=np.cross(front,right);C=np.column_stack([right,up,front]);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
 def render_pair(A,cam):
  im,ids,z=render(A.vertices,A.faces,cam,color=(105,165,220));ib,jd,zb=render(B.vertices,B.faces,cam,color=(245,164,48));take=(jd>=0)&(zb>z);im[take]=ib[take];return Image.fromarray(im)
 models={r['id']:r for r in data['models']};panels=[];checks=[]
 for hid in ['hypothesis_04','hypothesis_05']:
  tag=hid+'_plus_roll000';x=np.load(OUT/tag/'A_placed_mm.npz');A=trimesh.Trimesh(x['vertices'],x['faces'],process=False)
  pts=np.vstack([A.vertices,B.vertices]);center=(pts.min(0)+pts.max(0))/2;span=float(np.ptp((pts-center)@C,axis=0)[:2].max()*1.18);cam={'frame':C,'center_mm':center,'span_mm':span,'resolution':640}
  im=render_pair(A,cam);draw=ImageDraw.Draw(im);draw.text((12,10),hid+' | midpoint display',font=font,fill='black');draw.text((12,612),'Blue: generated A    Orange: complete B',font=font,fill='black');im.save(REP/(hid+'.png'));panels.append(im)
 for model in data['models']:
  scene=trimesh.load(model['path'],force='scene',process=False);assert len(scene.geometry)==2
  ts={k:topology(g) for k,g in scene.geometry.items()};assert all(t['is_volume'] and t['boundary_edges']==0 and t['nonmanifold_edges']==0 for t in ts.values());checks.append({'id':model['id'],'geometry_count':2,'topology':ts,'sha256':digest(model['path'])})
 sheet=Image.new('RGB',(1280,640),'white')
 for i,p in enumerate(panels):sheet.paste(p,(640*i,0))
 sheet.save(REP/'assembly_comparison.jpg',quality=95)
 # Representative demonstration only: fixed B, A moves along the established axis.
 tag='hypothesis_04_plus_roll000';row=next(r for r in data['records'] if r['id']==tag);x=np.load(OUT/tag/'A_placed_mm.npz');A=trimesh.Trimesh(x['vertices'],x['faces'],process=False);start=row['continuous_paths'][0]['start_A_center_axial_mm'];pts=np.vstack([A.vertices,A.vertices+start*a,B.vertices]);center=(pts.min(0)+pts.max(0))/2;span=float(np.ptp((pts-center)@C,axis=0)[:2].max()*1.15);cam={'frame':C,'center_mm':center,'span_mm':span,'resolution':640}
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x640','-r','12','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','20',str(REP/'insertion.mp4')];proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);frames=[]
 for i,t in enumerate(np.r_[np.linspace(start,0,30),np.zeros(12)]):
  moved=A.copy();moved.apply_translation(t*a);im=render_pair(moved,cam);d=ImageDraw.Draw(im);d.text((12,10),'Insertion demonstration | B fixed',fill='black',font=font);d.text((12,610),f'A axial offset: {t:.2f} mm | geometric motion',fill='black',font=font);proc.stdin.write(np.array(im).tobytes())
  if i in [0,10,20,29]:frames.append(im.resize((320,320)))
 proc.stdin.close();assert proc.wait()==0
 chk=subprocess.run(['ffmpeg','-v','error','-i',str(REP/'insertion.mp4'),'-f','null','-'],capture_output=True);assert chk.returncode==0
 strip=Image.new('RGB',(1280,320),'white')
 for i,im in enumerate(frames):strip.paste(im,(i*320,0))
 strip.save(REP/'insertion_steps.jpg',quality=94)
 rawmax=max(t['swept_intersection_mm3'] for r in data['records'] for t in r['continuous_paths']);iv=row['full_shaft_coverage_center_interval_mm'];allok=data['all_tested_feasible_with_numerical_tolerance']
 result={'geometric_feasibility_with_tolerance':allok,'hypothesis_pose_combinations':len(data['records']),'entry_directions_each':2,'maximum_raw_swept_overlap_mm3':rawmax,'radial_diagnostic_tolerance_mm':.001,'full_coverage_A_center_range_mm':iv,'range_length_mm':iv[1]-iv[0],'GLB_reload_checks':checks,'video_decoded':True,'ground_truth_accessed':False,'unique_assembly_pose':False,'physics_simulation':False}
 save_json(REP/'validation.json',result)
 with open(REP/'metrics.csv','w',newline='') as f:
  fields=['id','normal_sign','roll_degrees','feasible_with_numerical_tolerance','bore_length_mm','coverage_interval_length_mm'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data['records'])
 text=f'''# case_002 装配尝试

**结果：修正后的 A 与完整 B 可以在数值容差下同轴插合；尚不能确定唯一装配位置。**

固定 B，用已经找到的 A 孔轴对齐 B 轴线，把孔段中点放在轴段中点做展示。不使用原图片姿态或 A 的真实装配位置，不再改变孔径或零件大小。

| 项目 | 结果 |
|---|---|
| B 轴径 / 轴长 | 6.000 / 29.500 mm |
| A 孔段长度 | {row['bore_length_mm']:.3f} mm |
| 两种孔位对应 | 都能插合，未据此排除其中任何一个 |
| 正反面及绕轴角 | 每种对应检查两种正反面 × 0°/90°/180°/270°，共16组 |
| 插入路径 | 每组从两端插入，用连续扫掠体检查，均通过数值容差检查 |
| 孔段完全位于轴段内的范围 | A 孔段中心沿 B 轴在 [{iv[0]:.3f}, {iv[1]:.3f}] mm，共 {iv[1]-iv[0]:.3f} mm |

**“能够插合”的含义：** 这是几何检查和运动展示，没有运行物理仿真、摩擦或插入力计算。零间隙圆柱离散成多边形后仍有极小相交：最大约 {rawmax:.8f} mm³。仅在碰撞诊断中将 B 半径减去 0.001 mm 后，相交消失；导出的 A、B 均保持原尺寸，没有偷偷加间隙。因此结果表述为数值容差下可插合，不能称为严格零相交或可制造装配。

**为什么还没有唯一位置：** B 是一根直轴，没有轴肩。孔能套上轴，但缺少证据决定停在哪、哪一面朝前及绕轴转多少。两种近对称孔位对应也都能通过本次试验。图中居中位置只是展示约定，不能当作恢复了真实装配。

![装配展示](assembly_comparison.jpg)

[插入动画 MP4](insertion.mp4)（蓝色 A 沿轴移动，橙色 B 固定；代表候选04，非物理仿真）。

'''
 for model in data['models']:text+=f"- [{model['id']}：装配 GLB]({model['path']})\n"
 text+='\nGLB 内含独立的 A、B 两个物体，单位为米，可在三维查看器中整体打开。[逐组检查表](metrics.csv)。\n';(REP/'README.md').write_text(text)
 statefile=PROJECT/'reports/current_pipeline_status.json';state=read_json(statefile);state.update(latest_assembly_report=str(REP/'README.md'),latest_assembly_outcome='feasible_with_0.001mm_numerical_tolerance_multiple_poses',assembly_pose_solved=False);save_json(statefile,state)
 save_json(REP/'sources.json',{'assembly_script_sha256':digest(Path(__file__).with_name('try_regional_assembly.py')),'report_script_sha256':digest(Path(__file__)),'frozen_prediction_sha256':digest(OUT/'frozen_prediction.json')})
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
