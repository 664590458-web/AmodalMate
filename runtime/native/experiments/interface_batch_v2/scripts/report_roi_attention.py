"""Map frozen associations to surfaces, then evaluate old region hypotheses without GT."""
from common import *
from geometry import raster,unit
import numpy as np,trimesh
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
OUT=ROOT/'outputs/roi_attention_v1';REP=ROOT/'reports/roi_attention_v1'
def main():
 isolate_prediction(block_b=True);REP.mkdir(exist_ok=False);analysis=OUT/'analysis'
 for n,h in read_json(analysis/'frozen_scores.json')['files'].items():assert digest(analysis/n)==h
 data=np.load(analysis/'shape1024.npz');scores=data['scores'];points=data['points'];tree=cKDTree(points);series=data['record_scores'];summary=read_json(analysis/'summary.json');gen=read_json(OUT/'generation.json')
 def interpolate(vertices,values):
  results=[];distances=[]
  for start in range(0,len(vertices),100000):
   d,ix=tree.query(vertices[start:start+100000],k=4,workers=4);w=1/np.maximum(d,1e-8);w/=w.sum(1,keepdims=True);results.append(np.sum(values[ix]*w[:,:,None],axis=1));distances.append(d[:,0])
  return np.concatenate(results),np.concatenate(distances)
 raw=np.load(OUT/'raw.npz');v=raw['vertices'];f=raw['faces'];vs,dist=interpolate(v,scores);np.savez_compressed(analysis/'mesh_scores.npz',scores=vs,nearest_latent_distance=dist,source_vertices=v,source_faces_sha256=np.frombuffer(__import__('hashlib').sha256(f.tobytes()).digest(),dtype=np.uint8))
 # Freeze mapped scores before reading any old region IDs.
 save_json(analysis/'frozen_mesh_scores.json',{'mesh_sha256':digest(OUT/'raw.npz'),'scores_sha256':digest(analysis/'mesh_scores.npz'),'method':'four-nearest latent centers inverse distance; spatial field approximation only'})
 transfer=read_json(ROOT/'outputs/roi_surface_v1/geometry_transfer.json');scale=transfer['scale_mm_per_model_unit']
 colmin,colmax=np.quantile(vs,[.02,.98]);
 def color(x):
  t=np.clip((x-colmin)/max(colmax-colmin,1e-8),0,1)
  return np.column_stack([35+220*t,90+80*(1-abs(2*t-1)),235-210*t]).astype(np.uint8)
 colors=color(vs[:,0]);mesh=trimesh.Trimesh(v*scale*.001,f,vertex_colors=np.column_stack([colors,np.full(len(v),255,np.uint8)]),process=False);mesh.export(OUT/'A_attention_target.glb')
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
 sheet=Image.new('RGB',(1536,1120),'white');draw=ImageDraw.Draw(sheet)
 # Canonical fixed views, no recovered observation or assembly pose.
 for row,normal in enumerate([[0,-1,0],[0,1,0]]):
  n=unit(normal);right=unit(np.cross([0,0,1],n));up=np.cross(n,right);C=np.column_stack([right,up,n]);q=v@C;span=np.ptp(q[:,:2],axis=0).max()*1.15;p=q.copy();p[:,0]=q[:,0]/span*512+256;p[:,1]=256-q[:,1]/span*512
  for j,label in enumerate(['Target ROI','Control: rotate180','Control: flip left/right']):
   fc=color(vs[:,j])[f].mean(1).astype(np.uint8);im,_,_=raster(p,f.astype(np.int32),fc,512);sheet.paste(Image.fromarray(im),(j*512,row*560+40));draw.text((j*512+10,row*560+10),label+(' / side1' if row==0 else ' / side2'),font=font,fill='black')
 sheet.save(REP/'heatmaps.jpg',quality=94)
 image=Image.open(ROOT/'outputs/G4/model_input.png').convert('RGB');mask=Image.open(OUT/'input_roi.png').convert('L');ins=Image.new('RGB',(image.width*3,image.height+40),'white');d=ImageDraw.Draw(ins)
 for j,(label,m) in enumerate([('Target',mask),('Control: rotate180',mask.transpose(Image.Transpose.ROTATE_180)),('Control: flip',mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT))]):
  a=np.array(image).copy();sel=np.array(m)>0;a[sel]=(a[sel]*.5+np.array([255,40,30])*.5).astype(np.uint8);ins.paste(Image.fromarray(a),(j*image.width,40));d.text((j*image.width+10,10),label,font=font,fill='black')
 ins.save(REP/'input_masks.jpg',quality=94)
 # Existing regions are diagnostic only; frozen score values are not adjusted.
 x=np.load(transfer['source_mesh']);rv=x['vertices'];rf=x['faces'];allvalues=np.column_stack([scores[:,0],series[:,:,0].T]);rvs,_=interpolate(rv,allvalues);facevalues=rvs[rf].mean(1);tri=rv[rf];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5;top=facevalues[:,0]>=np.quantile(facevalues[:,0],.95);regions=[]
 for r in transfer['regions']:
  ids=np.load(r['faces_file'])['support_face_ids'];weights=area[ids];means=np.average(facevalues[ids],weights=weights,axis=0);coverage=float(area[ids[top[ids]]].sum()/max(area[top].sum(),1e-12));regions.append({'id':r['id'],'mean_target_enrichment':float(means[0]),'per_record_target_enrichment':means[1:].tolist(),'fraction_of_top5percent_surface_area_in_region':coverage,'region_surface_area_fraction':float(weights.sum()/area.sum())})
 preferred=max(regions,key=lambda r:r['mean_target_enrichment']);other=next(r for r in regions if r is not preferred);ratio=preferred['mean_target_enrichment']/other['mean_target_enrichment'];votes=sum(a>b for a,b in zip(preferred['per_record_target_enrichment'],other['per_record_target_enrichment']));control=summary['stages'][1]['control_checks'];protocol=read_json(ROOT/'reports/roi_attention_analysis_protocol.json');gate=protocol['screening_gate'];passes={'control_response':all(r['spearman']<gate['both_control_spearman_below'] and r['top5percent_IoU']<gate['both_control_top5percent_IoU_below'] for r in control),'region_ratio':ratio>gate['strongest_existing_region_ratio_above'],'layer_step_consistency':votes>=gate['same_preference_minimum_of_9_records'],'region_concentration':preferred['fraction_of_top5percent_surface_area_in_region']>=gate['primary_top5percent_area_inside_preferred_existing_region_minimum']}
 result={'probe_implemented':True,'source_geometry_same_as_original':gen['same_vertices_as_original'] and gen['same_faces_as_original'],'regions':regions,'weak_preference_only':preferred['id'],'region_ratio':ratio,'record_votes_for_preference':int(votes),'gates':passes,'pilot_gate_passed':all(passes.values()),'ground_truth_used':False,'unique_correspondence_proven':False,'attention_is_not_segmentation':True,'mesh_transfer_nearest_distance_native_quantiles':np.quantile(dist,[.5,.95,1]).tolist(),'control_checks':control};save_json(REP/'evaluation.json',result)
 text='# 从二维掩码追踪到三维：首次试验\n\n'
 text+='**已完成一次带记录的生成，并输出带颜色的三维关联图。** '+('预先设定的筛查条件通过，但仍需独立区域标注验证，不能当作已证明对应正确。' if all(passes.values()) else '**本次尚未通过可靠定位筛查，不能据此指定唯一目标孔。**')+'\n\n'
 text+='做法：沿用原MM补全图、原权重和种子42，在TRELLIS.2的两级形状生成中记录图像块与三维稀疏位置之间的注意力。记录3个采样时刻×3层×2级，共18份；所有记录和注意力头等权汇总，没有挑选最好看的层。目标掩码只用于读取关联，不修改模型条件。初始稀疏结构生成未做标签追踪，解码到网格采用同一三维坐标系内的空间插值，不是精确语义标签传递。\n\n'
 text+=f"原生成网格是否逐点逐面保持一致：**{'是' if result['source_geometry_same_as_original'] else '否，需视为一次相同设置的独立生成'}**。没有重跑MM，没有读取B、隐藏A真值或旧观察姿态来生成分数。\n\n"
 text+='| 检查 | 结果 |\n|---|---|\n'
 text+=f"| 两个旧区域的平均关联比值 | {ratio:.3f}，较高者为 {preferred['id']}；筛查要求超过1.5 |\n| 9份高分辨率记录支持同一偏好 | {votes}/9；要求至少8/9 |\n| 最强5%表面响应落入该旧区域的比例 | {preferred['fraction_of_top5percent_surface_area_in_region']:.1%}；要求至少50% |\n"
 for j,r in enumerate(control):text+=f"| 目标与对照{j+1}的相关性 / 最强5%重叠IoU | {r['spearman']:.3f} / {r['top5percent_IoU']:.3f} |\n"
 text+='\n两个旧区域仅在分数冻结后用于诊断，不作为正确答案。换掩码的对照用于检查响应是否随区域变化，不能等同于三维定位准确率。筛查阈值是本次预先设定的探索标准。\n\n![输入掩码及对照](input_masks.jpg)\n\n![三维关联分数](heatmaps.jpg)\n\n图中红色表示关联较强，蓝色较弱，三列共用色阶。这不是“红色一定属于目标”的分割图；孔内空腔没有实体网格，孔壁的标签仍需验证。\n\n'
 text+=f'[带目标关联颜色的 GLB]({OUT}/A_attention_target.glb)。原始分数在 outputs/roi_attention_v1/analysis/mesh_scores.npz，完整逐层记录在 trace/。\n\n'
 text+='**结论：** '+('已得到有区域区分能力的候选信号，下一步应以独立可确认的二维—三维对应检验，而不是直接开孔。' if all(passes.values()) else '目前只实现了生成过程中的关联记录，未实现可靠的三维区域身份继承。不能用注意力热图替代准确部件掩码；原有两个孔位的歧义暂未解决。')+' 本次未继续修改孔或装配。\n'
 (REP/'README.md').write_text(text);save_json(REP/'sources.json',{'analysis_protocol_sha256':digest(ROOT/'reports/roi_attention_analysis_protocol.json'),'frozen_score_sha256':digest(analysis/'frozen_scores.json'),'script_sha256':digest(Path(__file__))});print('EVALUATION',json.dumps(result),flush=True)
 state=read_json(PROJECT/'reports/current_pipeline_status.json');state.update(latest_region_tracking_report=str(REP/'README.md'),region_tracking_status='attention_probe_passed_screening_needs_validation' if all(passes.values()) else 'attention_probe_failed_unique_localization',gpu_work_running=False);save_json(PROJECT/'reports/current_pipeline_status.json',state)
if __name__=='__main__':main()
