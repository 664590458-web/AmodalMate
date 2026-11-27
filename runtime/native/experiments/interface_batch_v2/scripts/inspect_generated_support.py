"""Inspect MM-conditioned raw geometry directly; no input-image registration or GT."""
from common import *
from geometry import render,basis,unit
from revision_geometry import round_supports
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh

OUT=ROOT/'outputs/generated_support_v1';REP=ROOT/'reports/generated_support_v1'
def main():
 isolate_prediction(block_b=True);OUT.mkdir(exist_ok=False);REP.mkdir(parents=True,exist_ok=False)
 allowed=[ROOT/'outputs/G4/decoded_before_native_cleanup.npz',ROOT/'outputs/G4/raw.npz',ROOT/'outputs/solid_repair_final/raw.npz',ROOT/'outputs/mm/A_completed.png']
 reads=[]
 def guard(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if any(p.is_relative_to(ROOT/k) for k in ['inputs','outputs','reports','scoring_only']):
   if p.is_relative_to(OUT) or p.is_relative_to(REP):return
   if p not in allowed:raise PermissionError('Geometry inspection disallows observation fit, masks, scale and B: '+str(p))
   reads.append(str(p))
 sys.addaudithook(guard)
 protocol={'source':'MM-conditioned TRELLIS raw mesh','uses_original_image_registration':False,'uses_B_for_localization':False,'uses_GT':False,'generated_support_rule':'external round support, >=150deg angular bins, <=8% radial RMSE, >=15% parallel face sample support; hypotheses only, no target identity guarantee','partial_arc_change':'150deg diagnostic screening allows rounded ends; not validated as a reusable rule','sampling_seed':42,'samples':60000,'drilling':False}
 save_json(OUT/'protocol.json',protocol)
 records=[];panels=[];view=None
 for key,path in zip(['Decoded before cleanup','TRELLIS raw output','After solid repair'],allowed[:3]):
  x=np.load(path);v=x['vertices'];f=x['faces'];rng=np.random.default_rng(42);idx=rng.choice(len(f),min(60000,len(f)),replace=False);small=trimesh.Trimesh(v,f[idx],process=False);diag=np.linalg.norm(np.ptp(v,axis=0));found,diagnostics=round_supports(small,.06*diag,min_coverage=150)
  for i,c in enumerate(found):
   c['id']=f'outer_support_{i:02d}';c['hypothesis']='bore concentric with generated external round support; not an observed bore';c['coordinate_units']='TRELLIS native units; legacy *_mm field names are NOT metric here'
  if view is None:
   # Fixed display viewpoint chosen from mesh axes only. It is not an assembly or observation fit.
   C=basis(unit([1,1,.8]));view={'frame':C,'center_mm':((v.min(0)+v.max(0))/2).tolist(),'span_mm':float(max(np.ptp((v-np.array(v.mean(0)))@C,axis=0)[:2])*1.18),'resolution':640}
  im,_,_=render(v,f,view);panel=Image.fromarray(im);d=ImageDraw.Draw(panel)
  for c in found[:8]:
   o=np.array(c['origin_mm']);a=np.array(c['axis']);qq=(np.array([o-a*.2,o+a*.2])-np.array(view['center_mm']))@view['frame'];uv=np.column_stack([320+qq[:,0]/view['span_mm']*640,320-qq[:,1]/view['span_mm']*640]);d.line([tuple(z) for z in uv],fill='#ff2244',width=3)
  panel.save(OUT/(key.replace(' ','_')+'.png'));panels.append(panel)
  row={'stage':key,'mesh_sha256':digest(path),'vertices':len(v),'faces':len(f),'bounds_native':[v.min(0).tolist(),v.max(0).tolist()],'candidate_supports':found,'diagnostics':diagnostics};records.append(row);print(key,'supports',len(found),flush=True)
 result={'records':records,'data_files_read':sorted(set(reads)),'GT_used':False,'original_image_fit_used':False,'no_mesh_modified':True,'status':'geometry_hypotheses_only','caution':'150deg support does not prove a unique center or target identity; tangent support and axial persistence not validated'};save_json(OUT/'result.json',result)
 canvas=Image.new('RGB',(1920,690),'white');d=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
 for k,(row,panel) in enumerate(zip(records,panels)):canvas.paste(panel,(640*k,45));d.text((640*k+12,12),row['stage'],font=font,fill='black')
 canvas.save(REP/'stages.jpg',quality=94)
 save_json(OUT/'frozen.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}})
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
