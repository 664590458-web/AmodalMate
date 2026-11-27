from common import *
import importlib.util
import numpy as np,traceback,inspect

def main():
 require_gpu_authorization();denied=isolate_prediction(block_b=True)
 import torch,cumesh
 from cumesh.remeshing import remesh_narrow_band_dc
 src=ROOT/'outputs/G4/raw.npz';out=ROOT/'outputs/official_remesh_v1';out.mkdir(exist_ok=False)
 if read_json(ROOT/'outputs/G4/generation.json')['resolution']!=1024:raise RuntimeError('Unexpected source resolution')
 source_hash=digest(src);save_json(out/'protocol.json',{'source':str(src),'source_sha256':source_hash,'source_units':'native model coordinates','resolution':1024,'aabb':[[-.5,-.5,-.5],[.5,.5,.5]],'remesh_band':1,'remesh_project':0,'decimation_target':1000000,'initial_fill_max_perimeter':.03,'reference':'official TRELLIS.2 example.py and app.py remesh=True, band=1, project=0','postprocess_source_sha256':digest(Path(importlib.util.find_spec('o_voxel').origin).with_name('postprocess.py')),'remesh_source_sha256':digest(inspect.getfile(remesh_narrow_band_dc)),'generation_repeated':False,'GT_or_B_used':False,'blocked_paths':denied})
 x=np.load(src);v=torch.from_numpy(x['vertices'].astype(np.float32)).cuda();f=torch.from_numpy(x['faces'].astype(np.int32)).cuda();mesh=cumesh.CuMesh();mesh.init(v,f);start=time.time();torch.cuda.reset_peak_memory_stats();stages=[]
 def note(name,t):
  torch.cuda.synchronize();row={'stage':name,'seconds':time.time()-t,'vertices':mesh.num_vertices,'faces':mesh.num_faces};stages.append(row);print(row,flush=True)
 t=time.time();mesh.fill_holes(max_hole_perimeter=.03);v,f=mesh.read();note('initial_fill_holes',t)
 t=time.time();bvh=cumesh.cuBVH(v,f);rv,rf=remesh_narrow_band_dc(v,f,center=torch.zeros(3,device='cuda'),scale=1027/1024,resolution=1024,band=1,project_back=0,verbose=True,bvh=bvh);mesh.init(rv,rf);note('official_narrow_band_dual_contouring',t)
 np.savez_compressed(out/'before_simplification.npz',vertices=rv.cpu().numpy(),faces=rf.cpu().numpy());del rv,rf
 t=time.time();mesh.simplify(1000000,verbose=True);v,f=mesh.read();note('official_simplify',t);np.savez_compressed(out/'raw.npz',vertices=v.cpu().numpy(),faces=f.cpu().numpy())
 assert digest(src)==source_hash
 save_json(out/'processing.json',{'status':'completed','seconds':time.time()-start,'peak_GPU_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'stages':stages,'source_unchanged':True,'source_sha256':source_hash,'result_sha256':digest(out/'raw.npz')})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save_json(ROOT/'reports/remesh_v1_failure.json',{'status':'failed','error_type':type(e).__name__,'error':str(e)});traceback.print_exc();raise
