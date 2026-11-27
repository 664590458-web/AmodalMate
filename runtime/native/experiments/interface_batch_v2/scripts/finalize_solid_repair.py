from common import *
from interfaces import topology
import numpy as np,trimesh,manifold3d,gc
sys.path.insert(0,str(ROOT.parent/'repair_vendor'))
from skimage.measure import marching_cubes

def main():
 isolate_prediction(block_b=True);version=os.environ.get('SOLID_VERSION','solid_repair_v1');src=ROOT/'outputs'/version;out=ROOT/'outputs/solid_repair_final';out.mkdir(exist_ok=False)
 a=np.load(src/'filled_voxels.npz');shape=a['shape'];filled=np.unpackbits(a['packed'],count=int(np.prod(shape))).reshape(tuple(shape)).astype(bool);info=read_json(src/'repair.json');pitch=1/1024;s=info['fixed_scale_mm_per_model_unit'];print('extracting without decimation',flush=True)
 v,f,_,_=marching_cubes(filled,level=.5,spacing=(pitch,)*3,allow_degenerate=False);del filled;gc.collect();v+=a['lower']+.5*pitch;m=trimesh.Trimesh(v,f,process=False)
 if m.volume<0:m.invert()
 o=manifold3d.Manifold(manifold3d.Mesh64(np.asarray(m.vertices,np.float64),np.asarray(m.faces,np.uint64)));assert o.status()==manifold3d.Error.NoError;y=o.to_mesh64();m=trimesh.Trimesh(y.vert_properties[:,:3],y.tri_verts,process=False);top=topology(m);print(top,'zero faces',int((m.area_faces==0).sum()),flush=True)
 assert m.is_volume and (m.area_faces==0).sum()==0
 np.savez_compressed(out/'raw.npz',vertices=m.vertices,faces=m.faces);g=m.copy();g.apply_scale(s*.001);model=ROOT/'models/A_solid_repaired_final.glb';g.export(model);loaded=trimesh.load(model,force='mesh',process=False);assert loaded.is_volume and (loaded.area_faces==0).sum()==0
 # Test actual difference and intersection on the exported GLB, as consumed downstream.
 box=trimesh.creation.box(extents=loaded.extents*4);axis=int(np.argmax(loaded.extents));c=loaded.bounds.mean(0);c[axis]+=box.extents[axis]/2;box.apply_translation(c)
 cut=trimesh.boolean.difference([loaded,box],engine='manifold');removed=trimesh.boolean.intersection([loaded,box],engine='manifold');err=abs(cut.volume+removed.volume-loaded.volume)/loaded.volume
 assert cut.is_volume and removed.is_volume and err<1e-4
 info.update({'status':'final_candidate_pending_geometry_validation','source_variant':version,'method':info['method']+'; final extraction without decimation to avoid collinear degenerate faces','after':top,'exact_zero_area_faces':0,'GLB_exact_zero_area_faces':0,'boolean_test':{'difference_valid':bool(cut.is_volume),'intersection_valid':bool(removed.is_volume),'relative_volume_balance_error':float(err)},'model_sha256':digest(model)})
 save_json(out/'repair.json',info);save_json(out/'frozen_repair.json',{'files':{n:digest(out/n) for n in ['raw.npz','repair.json']}});print('FINAL_EXTRACTED',flush=True)
if __name__=='__main__':main()
