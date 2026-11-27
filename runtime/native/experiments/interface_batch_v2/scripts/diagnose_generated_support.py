"""Inspect support rejection without editing geometry or changing candidate positions."""
from common import *
from geometry import basis,unit,ray_hits
from revision_edit import ray_intervals
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh
OUT=ROOT/'outputs/generated_support_v2';REP=ROOT/'reports/generated_support_v2'
def main():
 isolate_prediction();prediction=read_json(OUT/'edit_results.json');sf=prediction['scale_mm_per_unit'];x=np.load(ROOT/'outputs/solid_repair_final/raw.npz');m=trimesh.Trimesh(x['vertices']*sf,x['faces'],process=False);assert digest(ROOT/'outputs/solid_repair_final/raw.npz')==prediction['source_repaired_mesh_sha256'];rows=[]
 for row in prediction['candidates']:
  c=row['support'];a=unit(c['axis']);o=np.array(c['origin_mm']);r=row['B_radius_mm'];P=basis(a);t=np.arange(64)*2*np.pi/64;offsets=np.vstack([np.zeros(3),1.15*r*(np.cos(t)[:,None]*P[:,0]+np.sin(t)[:,None]*P[:,1])]);ivs=ray_intervals(m,o,a,offsets);counts=[len(z) if z is not None else -1 for z in ivs];bad=[k for k,n in enumerate(counts) if n!=1];exact=[]
  # Independent exact triangle intersections for three representative failed rings.
  for k in bad[:3]:
   zz=ray_hits(m.vertices,m.faces,o+offsets[k],a);exact.append({'ray':k,'z_intersections_mm':zz.tolist(),'odd_intersection_count':bool(len(zz)%2),'intervals_mm':zz.reshape(-1,2).tolist() if len(zz)%2==0 else None})
  gaps=[float(b[0]-aa[1]) for z in ivs if z for aa,b in zip(z,z[1:])];lengths=[float(b-aa) for z in ivs if z for aa,b in z];record={'id':row['id'],'ray_wall_count_histogram':{str(k):counts.count(k) for k in sorted(set(counts))},'axial_ray_intervals_mm':ivs,'exact_checks':exact,'gap_mm_min':min(gaps) if gaps else None,'gap_mm_max':max(gaps) if gaps else None,'gap_mm_median':float(np.median(gaps)) if gaps else None,'material_interval_length_mm_min':min(lengths) if lengths else None,'candidate_not_changed':True};rows.append(record);print(row['id'],record['ray_wall_count_histogram'],'gaprange',record['gap_mm_min'],record['gap_mm_max'],flush=True)
  # Axial material bars: each row is a ray, white interruptions are gaps in the repaired shape.
  font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);img=Image.new('RGB',(1050,650),'white');d=ImageDraw.Draw(img);bounds=np.array([x for z in ivs if z for pair in z for x in pair]);lo,hi=bounds.min(),bounds.max();d.text((20,12),row['id']+' : material along 65 parallel rays',font=font,fill='black')
  for k,z in enumerate(ivs):
   y=60+k*8
   d.line((70,y,1000,y),fill='#eeeeee',width=4)
   for aa,b in z or []:d.line((70+(aa-lo)/(hi-lo)*930,y,70+(b-lo)/(hi-lo)*930,y),fill='#526d89',width=5)
  d.text((20,600),'White gaps interrupt material. Ray 0 is on the candidate axis.',font=font,fill='black');img.save(REP/(row['id']+'_support_rays.png'))
 save_json(REP/'support_diagnostics.json',{'records':rows,'GT_used':False,'observation_pose_used':False,'status':'support_rejection_diagnosed'})
if __name__=='__main__':main()
