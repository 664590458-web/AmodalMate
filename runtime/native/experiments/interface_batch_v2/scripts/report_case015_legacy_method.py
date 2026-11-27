"""Summarize the unchanged original case015 method and its original evaluation."""
from common import *
from geometry import render
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np,csv
OUT=ROOT/'outputs/rule_revision_v1'
REP=ROOT/'reports/legacy_method_summary'
FONT='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'

def label(d,xy,text,size=23):
    zh=ImageFont.truetype(FONT,size);en=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size);x,y=xy
    for ch in text:
        f=en if ord(ch)<128 else zh;d.text((x,y),ch,font=f,fill='#203044');x+=f.getlength(ch)

def main():
    REP.mkdir(parents=True,exist_ok=True)
    frozen=read_json(OUT/'frozen_prediction.json')
    for n,h in frozen['files'].items(): assert digest(OUT/n)==h
    score_path=ROOT/'reports/rule_revision_v1/score.json';align_path=ROOT/'reports/rule_revision_v1/visible_alignment.json'
    score=read_json(score_path)['rows'][0];align=read_json(align_path);R=np.array(align['best']['R']);t=np.array(align['best']['t'])
    edit_path=OUT/'axis_00/edit.json';edit=read_json(edit_path)
    tf=read_json(OUT/'geometry_transfer_missing.json');scale=tf['scale_mm_per_model_unit']
    gt=read_json(ROOT/'scoring_only/ground_truth.json');cam=read_json(ROOT/'scoring_only/camera.json')
    sources={'before':Path(tf['source_mesh']),'after':OUT/'axis_00/mesh_mm.npz','GT':ROOT/'scoring_only/A_true.npz','raw':ROOT/'outputs/official_geometry_standard/G4/raw.npz'}
    models={};images={};masks={}
    for key,path in sources.items():
        z=np.load(path);v=z['vertices'].astype(float)
        if key in ['before','raw']:v*=scale
        if key!='GT':v=v@R.T+t
        f=z['faces'];models[key]=(v,f);im,ids,_=render(v,f,cam);images[key]=Image.fromarray(im);masks[key]=ids>=0
    iou={k:float((masks[k]&masks['GT']).sum()/max((masks[k]|masks['GT']).sum(),1)) for k in ['raw','before','after']}
    combined=masks['before']|masks['after']|masks['GT'];yy,xx=np.where(combined);full=(int(xx.min()-18),int(yy.min()-28),int(xx.max()+19),int(yy.max()+29))
    C=np.array(cam['frame'])
    def px(p):
        q=(p-np.array(cam['center_mm']))@C;return np.array([384+q[0]*768/cam['span_mm'],384-q[1]*768/cam['span_mm']])
    pred_center=np.array(edit['support']['origin_mm'])@R.T+t;truth_center=np.mean(gt['mouths_mm'],axis=0);centers=np.array([px(pred_center),px(truth_center)]);lo=centers.min(0)-60;hi=centers.max(0)+60;zoom=tuple(np.r_[lo,hi].astype(int))
    sheet=Image.new('RGB',(1500,850),'white');d=ImageDraw.Draw(sheet)
    for i,(key,title) in enumerate([('before','开孔前：生成并修复'),('after','旧方案：按 B 开 5 mm 孔'),('GT','真实 A：仅用于评分')]):
        label(d,(i*500+18,18),title)
        for box,y,height in [(full,65,280),(zoom,420,350)]:
            im=ImageOps.contain(images[key].crop(box),(470,height));sheet.paste(im,(i*500+(500-im.width)//2,y+(height-im.height)//2))
        label(d,(i*500+18,380),'同一局部区域放大',18)
    label(d,(18,804),'同一相机、同一显示尺度；沿用旧评分的可见外表面刚性对齐，不缩放、不按孔位对齐。',17)
    sheet.save(REP/'comparison.jpg',quality=95)
    flow=Image.new('RGB',(1500,780),'white');d=ImageDraw.Draw(flow)
    panels=[('遮挡输入',Image.open(ROOT/'inputs/A_occluded.png')),('MM 补全',Image.open(ROOT/'outputs/mm/A_completed.png')),('TRELLIS.2 原始生成',images['raw']),('修复后的网格',images['before']),('旧方案开孔结果',images['after']),('真实 A / GT',images['GT'])]
    for i,(title,im) in enumerate(panels):
        x=i%3*500;y=i//3*390;label(d,(x+12,y+10),title);im=im.convert('RGB');arr=np.array(im);yy,xx=np.where(arr.min(2)<240)
        if len(xx):im=im.crop((max(0,int(xx.min()-16)),max(0,int(yy.min()-16)),min(im.width,int(xx.max()+17)),min(im.height,int(yy.max()+17))))
        im=ImageOps.contain(im,(470,300));flow.paste(im,(x+(500-im.width)//2,y+55+(300-im.height)//2))
    flow.save(REP/'pipeline.jpg',quality=95)
    wall=edit['checks']['wall_records'][0]['median_material_interval_mm'];thickness=float(wall[1]-wall[0]);lengths={k:float(np.ptp(v[:,2])) for k,(v,f) in models.items()}
    spatial=read_json(ROOT/'reports/rule_revision_v1/spatial_validation.json')['records'][0]
    metrics={'case':'case_015','method':'original_rule_revision_v1','source_prediction_manifest_sha256':digest(OUT/'frozen_prediction.json'),'original_scoring':score,'original_visible_alignment_reliable':align['reliable_for_diagnostic_metrics'],'visible_alignment_p95_mm':align['best']['p95_mm'],'derived_for_presentation':{'same_camera_silhouette_IoU':iou,'extent_along_GT_long_axis_mm':lengths,'local_material_thickness_mm':thickness},'geometry_checks':edit['checks'],'original_spatial_validation_passed':spatial['local_spatial_accepted'],'original_spatial_hypotheses':len(spatial['checks']),'original_spatial_hypotheses_passed':sum(x['passed'] for x in spatial['checks']),'assembly_solved':False,'original_models_modified':False,'new_generation':False,'new_geometry_edit':False}
    save_json(REP/'metrics.json',metrics)
    rows=[['目标孔径（mm）','未形成',f"{score['after_diameter_mm']:.3f}",f"{gt['diameter_mm']:.3f}"],['孔径误差（mm）','不可计算',f"{score['diameter_error_mm']:.3f}",'0'],['孔轴方向误差（°）','不可计算',f"{score['axis_error_deg']:.3f}",'0'],['局部孔轴位置偏差（mm）','不可计算',f"{score['local_axis_offset_mm']:.3f}",'0'],['局部材料厚度（mm）',f'{thickness:.3f}',f'{thickness:.3f}',f"{gt['wall_lengths_mm'][0]:.3f}"],['整体长轴跨度（mm）',f"{lengths['before']:.2f}",f"{lengths['after']:.2f}",f"{lengths['GT']:.2f}"],['完整轮廓 IoU ↑',f"{iou['before']:.4f}",f"{iou['after']:.4f}",'1.0000']]
    with (REP/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['指标','开孔前','旧方案开孔后','GT']);w.writerows(rows)
    table='| 指标 | 开孔前 | 旧方案开孔后 | GT |\n|---|---:|---:|---:|\n'+'\n'.join('| '+' | '.join(x)+' |' for x in rows)
    report=f'''# case_015：旧方案隐藏接口恢复实验

**结论：旧方案能够在生成零件的小圆头上建立5mm通孔，但孔位偏差约8.83mm，尚未实现准确的隐藏接口恢复。** 本报告仅整理原有实验，模型与旧评分保持不变。

## 实验目标与流程

A是带长槽的杆件，小圆头上的目标孔被遮挡；B是已知完整几何的轴，直径5mm。目标是利用A的可见部分恢复主体，再用B的轴径约束隐藏孔。

**遮挡图片 → MM二维补全 → TRELLIS.2生成三维 → 网格修复 → 图片估统一尺度 → 局部圆头定位与轴拟合 → 按B开孔 → 独立评分。**

MM补全和三维生成保留了长槽与小圆头，但没有生成目标小孔。旧方案利用图像中的局部圆弧及生成网格的外圆柱结构提出候选，假设孔与圆头同心；再用半径2.5mm的圆柱从修复网格中减去材料，形成通孔。图片观察姿态只用于局部对应，不当作装配姿态。采用零间隙，不训练网络。

![完整流程]({REP}/pipeline.jpg)

## 对照图与数据

![同视角开孔前、旧方案结果与GT]({REP}/comparison.jpg)

{table}

GT是用于评价的真实CAD。旧评分在预测冻结后，只依据可见外表面做刚性对齐，不改变尺度、不用隐藏孔壁对齐。“局部孔轴位置偏差”指该评分坐标下，预测轴线参考中心到真实轴线的垂直距离；不是完整装配位置误差。可见点配准距离的95分位约{align['best']['p95_mm']:.2f}mm，因此位置数据用于诊断，不作为精密计量。

局部厚度取孔周围检查线的中位材料跨度；开孔前后按同一候选轴测量。IoU是投影轮廓交并比，越接近1越一致；整体长度与IoU按原评分对齐重新汇总，未重新优化配准。

## 检查结果与问题

- **几何开孔有效**：65/65条贯通检查线通过，3层共384条孔壁检查线通过；结果闭合，边界边和非流形边均为0。
- **接口恢复未通过**：8个局部观察假设均未通过完整遮挡区域检查，其中6个改变了遮挡区外可见表面的深度。孔径正确不能代替孔位正确。
- **主体尺寸仍有差异**：生成件长轴跨度约{lengths['before']:.2f}mm，GT为{lengths['GT']:.2f}mm，局部厚度也偏大。后续需要分别检查尺度估计、生成形状和同心孔假设，不能把误差都归因于开孔操作。

本例证明了“利用B的轴径执行几何开孔”可行，尚不能证明准确恢复隐藏接口，也没有解决唯一装配位置。

## 文件与术语

- [旧方案开孔模型（GLB）]({OUT}/axis_00/A_drilled_candidate.glb)
- [可编辑数据表（CSV）]({REP}/metrics.csv)
- [完整数值及来源记录]({REP}/metrics.json)

GLB是可独立打开查看的三维模型文件。网格由顶点和三角面组成；布尔差集就是从一个实体中扣除另一个实体，本例用它开孔。MM负责补全二维外观，TRELLIS.2负责从图片生成三维；B只在生成之后约束孔径。
'''
    (REP/'README.md').write_text(report)
    paths=[*sources.values(),score_path,align_path,edit_path,ROOT/'inputs/A_occluded.png',ROOT/'outputs/mm/A_completed.png',OUT/'frozen_prediction.json']
    save_json(REP/'sources.json',{'source_hashes':{str(p):digest(p) for p in paths},'rendering_script':str(Path(__file__).resolve()),'new_model_generation':False,'old_predictions_unchanged':True})
    for n,h in frozen['files'].items():assert digest(OUT/n)==h
    print('Legacy report complete; original frozen prediction verified unchanged.',flush=True)
if __name__=='__main__':main()
