from common import *
from interfaces import topology
import numpy as np,trimesh,manifold3d,importlib.metadata

def load(p):
 x=np.load(p);return trimesh.Trimesh(x['vertices'],x['faces'],process=False)

def main():
 blocked=isolate_prediction(block_b=True);source=ROOT/'outputs/official_remesh_v1/raw.npz';out=ROOT/'outputs/topology_repair_v2';out.mkdir(exist_ok=False);start=time.time();before=load(source);h=digest(source)
 obj=manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.array(before.vertices,np.float32),tri_verts=np.array(before.faces,np.uint32)))
 if obj.status()!=manifold3d.Error.NoError:raise RuntimeError('Manifold rejected mesh: '+str(obj.status()))
 obj=obj.simplify(1e-7)
 if obj.status()!=manifold3d.Error.NoError:raise RuntimeError('Simplification failed')
 mesh=obj.to_mesh();after=trimesh.Trimesh(mesh.vert_properties[:,:3],mesh.tri_verts,process=False);top=topology(after)
 assert not np.any(after.area_faces<1e-16)
 assert top['is_volume'] and top['watertight'] and top['winding_consistent'];assert top['boundary_edges']==0 and top['nonmanifold_edges']==0
 np.savez_compressed(out/'raw.npz',vertices=after.vertices,faces=after.faces)
 scale=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];export=after.copy();export.apply_scale(scale*.001);dest=ROOT/'models/A_repaired.glb';export.export(dest);reloaded=trimesh.load(dest,force='mesh',process=False);assert reloaded.is_volume and np.isfinite(reloaded.vertices).all()
 # Test a neutral box cut through the model midpoint, unrelated to any mating interface.
 # This validates the actual downstream trimesh -> Manifold boolean path; it is NOT an assembly output.
 box=trimesh.creation.box(extents=after.extents*4);axis=int(np.argmax(after.extents));center=after.bounds.mean(0);center[axis]=(after.bounds[0,axis]+after.bounds[1,axis])/2+box.extents[axis]/2;box.apply_translation(center)
 kept=trimesh.boolean.difference([after,box],engine='manifold');removed=trimesh.boolean.intersection([after,box],engine='manifold')
 checks={'test':'midpoint box cut; validation only, not interface repair','difference_valid_volume':bool(kept.is_volume),'intersection_valid_volume':bool(removed.is_volume),'input_volume_native':float(after.volume),'difference_volume_native':float(kept.volume),'intersection_volume_native':float(removed.volume),'relative_volume_balance_error':float(abs(kept.volume+removed.volume-after.volume)/abs(after.volume))}
 assert checks['difference_valid_volume'] and checks['intersection_valid_volume'];assert checks['relative_volume_balance_error']<1e-4
 t0=topology(before);a=after.area_faces
 record={'status':'repaired_valid_solid','method':'Manifold3D canonical mesh export plus simplification at 1e-7 native units; no hull, voxel filling or manual hole closure','simplification_tolerance_native':1e-7,'nominal_tolerance_mm':1e-7*scale,'manifold_version':importlib.metadata.version('manifold3d'),'source_sha256':h,'result_sha256':digest(out/'raw.npz'),'before':t0,'after':top,'exact_zero_area_faces':int((a==0).sum()),'near_zero_area_faces_below_1e_16_native':int((a<1e-16).sum()),'minimum_triangle_area_native':float(a.min()),'duplicate_faces':int((~after.unique_faces()).sum()),'relative_signed_volume_change':float(abs(after.volume-before.volume)/abs(before.volume)),'boolean_test':checks,'GLB_reload_valid':bool(reloaded.is_volume),'GLB_units':'metres','fixed_scale_mm_per_model_unit':scale,'seconds':time.time()-start,'blocked_paths':blocked,'GT_B_or_image_pose_used':False,'model_inference_repeated':False}
 assert digest(source)==h;save_json(out/'repair.json',record);save_json(out/'frozen_repair.json',{'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print(ROOT.name,json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
