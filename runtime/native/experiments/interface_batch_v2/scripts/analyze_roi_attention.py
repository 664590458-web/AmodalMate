"""Freeze image-to-latent associations before looking at prior region hypotheses."""
from common import *
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
OUT=ROOT/'outputs/roi_attention_v1'
def main():
 isolate_prediction(block_b=True)
 pred=read_json(OUT/'generation.json');assert pred['status']=='success'
 for n,h in read_json(OUT/'frozen_generation.json')['files'].items():assert digest(OUT/n)==h
 recs=read_json(OUT/'trace/records.json');analysis=OUT/'analysis';analysis.mkdir(exist_ok=False);rows=[]
 for stage in ['shape512','shape1024']:
  series=[];coords=None;special=[];areas=None
  for rec in recs:
   if rec['stage']!=stage:continue
   x=np.load(OUT/'trace'/rec['file']);mass=x['mass'].mean(1);score=mass[:,:3]/np.maximum(mass[:,3:4],1e-8)/x['mask_patch_fraction'][None];assert np.isfinite(score).all()
   if coords is None:coords=x['coords'];areas=x['mask_patch_fraction']
   else:assert np.array_equal(coords,x['coords'])
   series.append(score);special.append(float(mass[:,4].mean()))
  series=np.array(series);scores=series.mean(0);grid=int(stage.replace('shape',''))//16;xyz=(coords[:,1:]+.5)/grid-.5
  np.savez_compressed(analysis/(stage+'.npz'),coords=coords,points=xyz,scores=scores,record_scores=series,mask_patch_fraction=areas)
  controls=[];qtop=scores[:,0]>=np.quantile(scores[:,0],.95)
  for j in [1,2]:
   other=scores[:,j]>=np.quantile(scores[:,j],.95);controls.append({'control_index':j,'spearman':float(spearmanr(scores[:,0],scores[:,j]).statistic),'top5percent_IoU':float((qtop&other).sum()/(qtop|other).sum())})
  selected=coords[qtop,1:];pairs=cKDTree(selected).query_pairs(1.01,output_type='ndarray');graph=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(selected),len(selected)));n,labels=connected_components(graph,directed=False);sizes=np.sort(np.bincount(labels))[::-1]
  stability=[float(spearmanr(scores[:,0],s[:,0]).statistic) for s in series]
  row={'stage':stage,'queries':len(scores),'records':len(series),'special_token_mass_mean':float(np.mean(special)),'target_enrichment_quantiles':np.quantile(scores[:,0],[0,.05,.5,.95,1]).tolist(),'control_checks':controls,'record_to_aggregate_spearman':stability,'top5percent_connected_components':int(n),'largest_component_fraction':float(sizes[0]/len(selected)),'largest_component_sizes':sizes[:10].tolist()};rows.append(row);print('ANALYSIS',json.dumps(row),flush=True)
 save_json(analysis/'summary.json',{'stages':rows,'no_GT_pose_B_prior_regions_used':True,'primary_stage':'shape1024'})
 save_json(analysis/'frozen_scores.json',{'files':{p.name:digest(p) for p in analysis.iterdir() if p.is_file()},'generation_frozen_sha256':digest(OUT/'frozen_generation.json')})
if __name__=='__main__':main()
