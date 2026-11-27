from common import *
from edit_localized_interface import radial_check
import numpy as np,trimesh

def main():
 isolate_prediction();out=ROOT/'outputs/regional_interface_check_v1';f=read_json(out/'frozen_checks.json');assert digest(out/'checks.json')==f['files']['checks.json'];c=read_json(out/'checks.json');s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];x=np.load(ROOT/'outputs/official_geometry_standard/G4/raw.npz');m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);rows=[]
 for r in c['records']:
  if len(r['local_candidates'])!=1:continue
  d=radial_check(m,r['local_candidates'][0],c['B_diameter_mm']/2);rows.append({'id':r['id'],'before_solid_repair':d,'after_solid_repair':r['measurement'],'median_diameter_change_from_repair_mm':2*(r['measurement']['median_radius_mm']-d['median_radius_mm']),'unrepaired_mesh_measurement_is_local_ray_diagnostic_only':True})
 result={'records':rows,'GT_used':False,'no_new_selection':True,'B_diameter_mm':c['B_diameter_mm'],'decision':'no subtraction: existing hole already present and median bore exceeds B; subtracting material cannot shrink it. Retain observation hypotheses; no additive repair in this experiment.'};save_json(out/'repair_effect.json',result);save_json(out/'frozen_final.json',{'files':{n:digest(out/n) for n in ['checks.json','repair_effect.json']}});print(json.dumps(result),flush=True)
if __name__=='__main__':main()
