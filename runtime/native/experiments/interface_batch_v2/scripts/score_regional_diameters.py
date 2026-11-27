"""Evaluation only. Prediction/decision are frozen before loading hidden A dimensions."""
from common import *

def main():
 out=ROOT/'outputs/regional_interface_check_v1';frozen=read_json(out/'frozen_final.json')
 for n,h in frozen['files'].items():assert digest(out/n)==h
 c=read_json(out/'checks.json');effect=read_json(out/'repair_effect.json');gt=read_json(ROOT/'scoring_only/ground_truth.json');rows=[]
 for r in c['records']:
  if not r['measurement']:continue
  d=2*r['measurement']['median_radius_mm'];rows.append({'id':r['id'],'GT_diameter_mm':gt['diameter_mm'],'B_diameter_mm':c['B_diameter_mm'],'generated_repaired_median_diameter_mm':d,'diameter_absolute_error_mm':abs(d-gt['diameter_mm']),'wall_hit_fraction':r['measurement']['wall_hit_fraction'],'local_target_position_error_mm':None,'global_assembly_position_error_mm':None,'hypothesis_correspondence_verified_against_GT':False,'B_edit_performed':False})
 result={'rows':rows,'scope':'diameter diagnostics for pre-frozen local region hypotheses; no GT-based choice or geometric registration','position_metrics':'not computed: unique object correspondence and assembly pose not established','decision_frozen_sha256':digest(out/'frozen_final.json'),'no_feedback_to_prediction':True};save_json(ROOT/'reports/regional_interface_check_v1/metrics.json',result)
 for n,h in frozen['files'].items():assert digest(out/n)==h
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
