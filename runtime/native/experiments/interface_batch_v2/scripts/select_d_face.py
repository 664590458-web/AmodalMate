"""Select the largest planar D-face under the user's side-face rule; visualize a proposed opening."""
from common import *
from geometry import basis,render
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def main():
 isolate_prediction();out=ROOT/'outputs/d_face_rule_v1';rep=ROOT/'reports/d_face_rule_v1'
 for name,h in read_json(out/'frozen.json')['files'].items():assert digest(out/name)==h
 pred=read_json(out/'prediction.json');ranked=sorted(pred['candidate_faces'],key=lambda r:-r['footprint_area_native']);assert ranked;g=ranked[0];s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];r=read_json(ROOT/'inputs/B_fit.json')['radius_mm'];ratio=g['footprint_area_native']/ranked[1]['footprint_area_native'] if len(ranked)>1 else None;record={'selection_rule':'largest planar D-shaped face, following user-designated large side face; no original-image pose fit','selected':g,'area_ratio_to_second_D_face':ratio,'hole_center_mm':(np.array(g['hole_center_native'])*s).tolist(),'axis':g['plane_normal'],'B_hole_diameter_mm':2*r,'scale_mm_per_unit':s,'concentricity_is_assumption':True,'GT_used':False,'cutting_performed':False,'opposite_side_geometry_validated':False,'threeD_image_correspondence_independently_verified':False,'candidate_only':True}
 save_json(out/'selected_face.json',record)
 x=np.load(ROOT/'outputs/G4/raw.npz');v=x['vertices'];f=x['faces'];P=basis(g['plane_normal']);R=np.eye(3);R[:2,:2]=g['rotation_2d'];C=P@R;q=v@C;center=C@np.r_[(q[:,:2].min(0)+q[:,:2].max(0))/2,0];span=float(max(np.ptp(q[:,:2],axis=0))*1.17);im,_,_=render(v,f,{'frame':C,'center_mm':center,'span_mm':span,'resolution':640});img=Image.fromarray(im);d=ImageDraw.Draw(img);o=np.array(g['hole_center_native']);qq=(o-center)@C;cx,cy=320+qq[0]/span*640,320-qq[1]/span*640;rad=g['radius']/span*640;hole=r/s/span*640
 # Display the fitted semicircular side boundary, not a second existing hole.
 arc=[]
 for t in np.linspace(np.pi/2,3*np.pi/2,160):arc.append((cx+rad*np.cos(t),cy-rad*np.sin(t)))
 d.line(arc,fill='#00dca7',width=4);d.ellipse((cx-hole,cy-hole,cx+hole,cy+hole),outline='#ff3348',width=3);d.line((cx-10,cy,cx+10,cy),fill='#ff3348',width=3);d.line((cx,cy-10,cx,cy+10),fill='#ff3348',width=3)
 canvas=Image.new('RGB',(640,720),'white');canvas.paste(img,(0,40));d=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);d.text((12,10),'Planar D-face: concentric bore proposal',font=font,fill='black');d.text((12,684),'Green: outer arc. Red: proposed 60 mm bore (not cut).',font=font,fill='black');canvas.save(rep/'selected_face_proposal.png')
 text=f'''# case_061：D形侧面同心开孔规则

**已在原始生成网格的大块D形侧面上提出一个孔位候选，尚未切削。**

这类是“缺失孔的新建定位”，不是从多个现有孔中选孔。

规则：识别较大的平面D形侧面 → 用半圆端和相切直边拟合外轮廓 → 取半圆圆心为候选孔心 → 侧面法线为孔轴 → B提供60mm孔径。

本次最大D形平面的轮廓面积约为第二个小面片的 **{ratio:.2f}倍**。按用户指定的大侧面规则选择它，没有沿用之前两组全局圆柱拟合。其D形轮廓拟合的归一化误差约 **{g['relative_boundary_rmse']*100:.2f}%**（诊断量，不是孔位GT误差）。

![绿色为拟合外圆弧，红色为拟开孔的孔口及孔心；当前仍是标记](selected_face_proposal.png)

“孔与圆头同心”是显式几何规则，不是识别到了被遮挡的真实孔。定位过程没有使用GT或原图观察配准；旧统一尺度仅用于把B的直径换到模型单位。选面依据生成几何的大D形平面，尚未独立验证二维目标面的三维对应。

本轮完成孔心与法向候选。实际开孔需另查这个新候选的贯穿支撑，之前其他候选的内部间隙结论不能直接沿用。没有生成已开孔GLB或装配结果。
'''
 (rep/'README.md').write_text(text);save_json(out/'selection_frozen.json',{'selected_face_sha256':digest(out/'selected_face.json'),'original_prediction_sha256':digest(out/'prediction.json')});print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
