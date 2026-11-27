"""Check only the input-ROI-selected surface regions; do not enumerate global holes."""
from common import *
from interfaces import detect
from edit_localized_interface import radial_check
import numpy as np,trimesh

def main():
 isolate_prediction();out=ROOT/'outputs/regional_interface_check_v1';out.mkdir(exist_ok=False);srcdir=ROOT/'outputs/roi_surface_v1';frozen=read_json(srcdir/'frozen_regions.json')
 for name,h in frozen['files'].items():assert digest(srcdir/name)==h
 transfer=read_json(srcdir/'geometry_transfer.json');assert not transfer['contains_camera_or_observation_pose'];src=Path(transfer['source_mesh']);assert digest(src)==transfer['source_mesh_sha256'];s=transfer['scale_mm_per_model_unit'];B=read_json(ROOT/'inputs/B_fit.json');r=B['radius_mm'];pitch=read_json(ROOT/'outputs/solid_repair_final/repair.json')['pitch_mm']
 def deny_pose(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve()
   if p.name in ['fit.json','observation_only.json','regions.json','diagnostics.json','camera.json'] or p.suffix.lower() in ['.png','.jpg']:raise PermissionError('Regional geometry checker must not read image pose or imagery')
 sys.addaudithook(deny_pose);x=np.load(src);m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);rows=[]
 for region in transfer['regions']:
  p=Path(region['faces_file']);assert digest(p)==region['faces_sha256'];ids=np.load(p)['support_face_ids'];assert len(ids)>0 and ids.min()>=0 and ids.max()<len(m.faces);local=m.submesh([ids],append=True,repair=False);found,diag=detect(local,r,1);row={'id':region['id'],'source_faces':len(ids),'searched_full_mesh':False,'local_candidates':found,'conditional_on_observation_hypothesis':True,'edit_performed':False,'measurement':None};print(region['id'],'local candidates',len(found),flush=True)
  if len(found)!=1:row.update(status='local_interface_evidence_ambiguous_or_missing');rows.append(row);continue
  c=found[0];measurement=radial_check(m,c,r);delta=measurement['median_radius_mm']-r;row.update(measurement=measurement,median_radius_minus_B_mm=delta,repair_resolution_mm=pitch)
  if measurement['wall_hit_fraction']<.95:status='incomplete_wall'
  elif measurement['p05_radius_mm']>=r-pitch and measurement['p95_radius_mm']<=r+pitch:status='B_size_compatible_at_repair_resolution'
  elif delta>pitch:status='oversized_hole_subtraction_cannot_restore'
  else:status='possible_local_edit_requires_correspondence_resolution'
  row['status']=status;rows.append(row);print(json.dumps(row),flush=True)
 result={'status':'regional_checks_complete','records':rows,'B_diameter_mm':2*r,'B_fields_used':['radius_mm'],'source_mesh_sha256':digest(src),'geometry_transfer_sha256':digest(srcdir/'geometry_transfer.json'),'unique_correspondence_proven':False,'global_assembly_pose_solved':False,'GT_used':False,'image_pose_used_for_edit_or_assembly':False,'B_edit_performed':False,'no_global_hole_search':True,'interpretation':'compatible size at voxel-repair resolution is a consistency check, not proof of exact CAD recovery or mating clearance'};save_json(out/'checks.json',result);save_json(out/'frozen_checks.json',{'files':{'checks.json':digest(out/'checks.json')}})
if __name__=='__main__':main()
