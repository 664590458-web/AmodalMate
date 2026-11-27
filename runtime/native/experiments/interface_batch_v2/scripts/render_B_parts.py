"""Display the three fixed B inputs; CPU only, no prediction or scoring changes."""
from pathlib import Path
import os,json
E=Path(__file__).resolve().parents[1]
os.environ['NUMBA_CACHE_DIR']=str(E/'cache/B_display_numba')
import numpy as np
import trimesh
from PIL import Image,ImageDraw,ImageFont
from geometry import render,unit,basis

out=E/'reports/B_parts';out.mkdir(parents=True,exist_ok=True)
fontpath='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font=ImageFont.truetype(fontpath,26);small=ImageFont.truetype(fontpath,22)
sheet=Image.new('RGB',(1560,680),'white');d=ImageDraw.Draw(sheet)
latin={size:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size) for size in [22,26]}
def label(xy,text,font,fill):
 x,y=xy
 for ch in text:
  f=latin[font.size] if ord(ch)<256 else font
  d.text((x,y),ch,font=f,fill=fill);x+=f.getlength(ch)
label((25,12),'三例的完整 B 部件（来自原始 CAD，非生成结果）',font=font,fill='#172536')
label((25,53),'各列独立缩放展示，不能直接按图中大小比较实物尺寸。',font=small,fill='#626c75')
rows=[]
for i,c in enumerate(['case_015','case_021','case_061']):
 p=E/c;fit=json.loads((p/'inputs/B_fit.json').read_text());m=trimesh.load(p/'inputs/B_full.ply',force='mesh',process=False)
 a=unit(fit['axis']);P=basis(a);n=unit(.35*a+.45*P[:,0]+.82*P[:,1]);x=unit(a-n*(a@n));y=np.cross(n,x);C=np.column_stack([x,y,n]);q=m.vertices@C;center=((q.min(0)+q.max(0))/2)@C.T;span=max(np.ptp(q[:,0]),np.ptp(q[:,1]))*1.18
 im,_,_=render(m.vertices,m.faces,{'frame':C,'center_mm':center,'span_mm':span,'resolution':500},color=(235,169,76));image=Image.fromarray(im);image.save(out/(c+'_B.png'));sheet.paste(image,(520*i+10,115))
 length=float(np.ptp((m.vertices-np.array(fit['origin_mm']))@a));seg=float(np.linalg.norm(np.diff(fit['endpoints_mm'],axis=0)));diam=fit['diameter_mm']
 label((520*i+25,100),c+' · B',font=font,fill='#172536')
 label((520*i+25,596),f'配合轴径 {diam:g} mm',font=font,fill='#172536');label((520*i+25,635),f'沿轴总长 {length:g} mm',font=small,fill='#626c75')
 g=m.copy();g.apply_scale(.001);g.export(out/(c+'_B_metres.glb'))
 rows.append({'case':c,'source':str(p/'inputs/B_full.ply'),'mating_diameter_mm':diam,'fitted_segment_length_mm':seg,'full_axial_extent_mm':length,'mesh_bounds_mm':m.bounds.tolist(),'vertices':len(m.vertices),'faces':len(m.faces),'glb_units':'metres'})
sheet.save(out/'comparison.png');(out/'dimensions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n');print(json.dumps(rows,ensure_ascii=False,indent=2))
