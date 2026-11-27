from common import *
import argparse,numpy as np,traceback

def main(group):
 isolate_prediction(block_b=True)
 import torch,cumesh,trimesh
 out=ROOT/'outputs/official_geometry_standard'/group;out.mkdir(parents=True,exist_ok=True)
 if (out/'raw.npz').exists():raise RuntimeError('Existing standard pipeline result; refusing unrecorded overwrite')
 src=ROOT/'outputs'/group/'raw.npz';a=np.load(src);v=torch.tensor(a['vertices'],dtype=torch.float32,device='cuda');f=torch.tensor(a['faces'],dtype=torch.int32,device='cuda');mesh=cumesh.CuMesh();mesh.init(v,f);start=time.time();torch.cuda.reset_peak_memory_stats();stages=[]
 def note(label,t):
  torch.cuda.synchronize();stages.append({'stage':label,'vertices':mesh.num_vertices,'faces':mesh.num_faces,'seconds':time.time()-t});print(stages[-1],flush=True)
 t=time.time();mesh.fill_holes(max_hole_perimeter=3e-2);note('initial_hole_fill',t)
 t=time.time();mesh.simplify(3000000,verbose=False);note('simplify_3x_target',t)
 for k in [1,2]:
  t=time.time();mesh.remove_duplicate_faces();mesh.repair_non_manifold_edges();mesh.remove_small_connected_components(1e-5);mesh.fill_holes(max_hole_perimeter=3e-2);note(f'official_cleanup_{k}',t)
  if k==1:
   t=time.time();mesh.simplify(1000000,verbose=False);note('simplify_final_target',t)
 t=time.time();mesh.unify_face_orientations();note('unify_face_orientations',t)
 v,f=mesh.read();va=v.cpu().numpy();fa=f.cpu().numpy();np.savez_compressed(out/'raw.npz',vertices=va,faces=fa)
 m=trimesh.Trimesh(va,fa,process=False);m.export(out/'raw.glb')
 save_json(out/'processing.json',{'status':'processed','source_sha256':digest(src),'seconds':time.time()-start,'peak_GPU_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'stages':stages,'source':'installed o_voxel.postprocess.to_glb remesh=False geometry branch','params':{'remesh':False,'decimation_target_faces':1000000,'small_component_min_area_normalized':1e-5,'max_hole_perimeter_normalized':.03},'assembly_registration_used':False,'B_used':False,'GT_used':False,'no_generator_rerun':True,'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'is_volume':bool(m.is_volume),'signed_volume_model_units3':float(m.volume)})
 mesh.simplify(12000,verbose=False);pv,pf=mesh.read();np.savez_compressed(out/'fit_proxy.npz',vertices=pv.cpu().numpy(),faces=pf.cpu().numpy())
 print(group,'standard branch processed',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--group',choices=['G4'],required=True);g=p.parse_args().group
 try:main(g)
 except Exception as e:save_json(ROOT/'outputs/official_geometry_standard'/g/'processing.json',{'status':'failed','error_type':type(e).__name__,'error':str(e)});traceback.print_exc();raise
