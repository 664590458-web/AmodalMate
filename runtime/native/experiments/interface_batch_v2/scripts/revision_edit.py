"""New missing-bore branch. Geometry-only editor receives local support axes, never image poses."""
from common import *
from geometry import unit,basis,ray_hits
from interfaces import topology
from resize_regional_bore import mesh
import manifold3d as md
from trimesh.ray.ray_pyembree import RayMeshIntersector
from edit_localized_interface import radial_check as legacy_radial_check
import numpy as np,trimesh,traceback

def solid(m):
 obj=md.Manifold(md.Mesh64(np.array(m.vertices,dtype=np.float64,copy=True,order="C"),np.array(m.faces,dtype=np.uint64,copy=True,order="C")))
 if obj.status()!=md.Error.NoError:raise ValueError(str(obj.status()))
 return obj

def ray_intervals(m,o,a,offsets,expected=None):
 start=float(((m.vertices-o)@a).min()-np.linalg.norm(m.extents));orig=o+offsets+a*start;ray=RayMeshIntersector(m);hit,ir,_=ray.intersects_location(orig,np.broadcast_to(a,orig.shape),multiple_hits=True);z=(hit-o)@a;rows=[]
 for i in range(len(orig)):
  t=np.unique(np.round(np.sort(z[ir==i]),8))
  if len(t)==0 or len(t)%2 or (expected is not None and len(t)//2!=expected):
   exact=ray_hits(m.vertices,m.faces,orig[i],a);t=exact[exact>=0]+start
  rows.append(t.reshape(-1,2).tolist() if len(t)%2==0 else None)
 return rows

def radial_check(m,c,r):
 a=unit(c['axis']);o=np.array(c['origin_mm']);P=basis(a);lo,hi=c['wall_intervals_mm'][0];theta=np.arange(128)*2*np.pi/128;dirs=np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1];orig=np.concatenate([np.broadcast_to(o+a*z,(128,3)) for z in np.linspace(lo+.2*(hi-lo),hi-.2*(hi-lo),3)]);dirs=np.tile(dirs,(3,1));hit,ids,_=RayMeshIntersector(m).intersects_location(orig,dirs,multiple_hits=False);dist=np.full(len(orig),np.nan);dist[ids]=np.linalg.norm(hit-orig[ids],axis=1);missing=np.flatnonzero(~np.isfinite(dist)|(dist>=2*r))
 for i in missing:
  exact=ray_hits(m.vertices,m.faces,orig[i],dirs[i]);positive=exact[exact>1e-8]
  if len(positive):dist[i]=positive.min()
 valid=np.isfinite(dist)&(dist<2*r);good=dist[valid]
 return {'sections':3,'rays_per_section':128,'wall_hit_fraction':float(valid.mean()),'median_radius_mm':float(np.median(good)) if len(good) else None,'p05_radius_mm':float(np.percentile(good,5)) if len(good) else None,'p95_radius_mm':float(np.percentile(good,95)) if len(good) else None,'exact_triangle_fallback_rays':len(missing),'section_wall_hit_fractions':valid.reshape(3,128).mean(1).tolist()}

def drill(m,c,r,expected):
 a=unit(c['axis']);o=np.array(c['origin_mm']);P=basis(a);theta=np.arange(64)*2*np.pi/64;directions=np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1];offsets=np.vstack([np.zeros((1,3)),1.15*r*directions]);intervals=ray_intervals(m,o,a,offsets,expected=expected)
 if not intervals[0]:raise ValueError('Axis has no filled material; this is not a supported missing-bore candidate. Existing-bore branch must supply inward-wall evidence.')
 if any(v is None or len(v)!=expected for v in intervals):raise ValueError('Expected support wall count is not present around full proposed bore; do not create missing support structures.')
 zz=np.array(intervals);base=solid(m);result=base;records=[];pitch_margin=max(np.linalg.norm(m.extents)*1e-6,.001)
 for w in range(expected):
  lo=float(zz[:,w,0].min()-pitch_margin);hi=float(zz[:,w,1].max()+pitch_margin)
  if w and lo<=records[-1]['cut_interval_mm'][1]:raise ValueError('Two proposed supports overlap or lack a preserved gap.')
  T=np.eye(4);T[:3,:3]=P;T[:3,3]=o+a*(lo+hi)/2;cut=trimesh.creation.cylinder(radius=r,height=hi-lo,sections=512,transform=T);result=result-solid(cut);records.append({'cut_interval_mm':[lo,hi],'median_material_interval_mm':np.median(zz[:,w,:],axis=0).tolist()})
 after=mesh(result);top=topology(after)
 if not (top['is_volume'] and top['boundary_edges']==0 and top['nonmanifold_edges']==0):raise ValueError('Edited topology invalid')
 bore=ray_intervals(after,o,a,np.vstack([np.zeros((1,3)),.98*r*directions]))
 if any(row is None or len(row) for row in bore):raise ValueError('Proposed bore is not fully traversable')
 checks=[]
 for w in records:
  candidate={'axis':a.tolist(),'origin_mm':o.tolist(),'wall_intervals_mm':[w['median_material_interval_mm']]};check=radial_check(after,candidate,r);checks.append(check)
  if check['wall_hit_fraction']<.99 or abs(check['median_radius_mm']-r)>.002:raise ValueError('Bore wall incomplete or numerical radius failed')
 return result,mesh(base-result),{'wall_records':records,'bore_checks':checks,'topology':top,'through_rays_clear':65,'new_hole_created':True}

def main():
 isolate_prediction();out=ROOT/'outputs/rule_revision_v1';tf=read_json(out/'geometry_transfer_missing.json');assert not tf['contains_observation_pose'];assert digest(tf['source_mesh'])==tf['source_mesh_sha256'];x=np.load(tf['source_mesh']);s=tf['scale_mm_per_model_unit'];m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);r=read_json(ROOT/'inputs/B_fit.json')['radius_mm'];kind=read_json(ROOT/'inputs/observation.json')['interface_class'];expected=1 if kind=='single_wall' else 2;results=[]
 for g in tf['axis_groups']:
  sub=out/g['id'];sub.mkdir(exist_ok=True);row={'id':g['id'],'rule':'missing_bore_at_concentric_external_support','status':'pending','support':g['support'],'B_radius_mm':r,'concentricity_assumption':True,'GT_used':False,'assembly_pose_known':False}
  try:
   result,removed,checks=drill(m,g['support'],r,expected);after=mesh(result);np.savez_compressed(sub/'mesh_mm.npz',vertices=after.vertices,faces=after.faces);np.savez_compressed(sub/'removed_mm.npz',vertices=removed.vertices,faces=removed.faces);portable=mesh(result.simplify(1e-5));portable.apply_scale(.001);portable.export(sub/'A_drilled_candidate.glb');back=trimesh.load(sub/'A_drilled_candidate.glb',force='mesh',process=False);assert back.is_volume and not (back.area_faces==0).any();row.update(status='drilled_pending_spatial_validation',checks=checks,removed_volume_mm3=float(removed.volume),model=str(sub/'A_drilled_candidate.glb'))
  except Exception as e:row.update(status='edit_rejected',reason=str(e));traceback.print_exc()
  save_json(sub/'edit.json',row);results.append(row)
 record={'case':ROOT.name,'interface_class':kind,'expected_support_walls':expected,'candidates':results,'status':'missing_bore_candidates_edited' if any(x['status'].startswith('drilled') for x in results) else 'missing_bore_location_unresolved','no_center_fallback':True,'GT_used':False};save_json(out/'prediction.json',record);save_json(out/'frozen_prediction.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='frozen_prediction.json'}});print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
