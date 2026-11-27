from common import *
from interfaces import topology
import numpy as np,trimesh,manifold3d,gc
from scipy.ndimage import binary_closing,binary_fill_holes,generate_binary_structure
from trimesh.ray.ray_pyembree import RayMeshIntersector

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/solid_repair_v2';out.mkdir(exist_ok=True);src=ROOT/'outputs/official_geometry_standard/G4/raw.npz';x=np.load(src);m=trimesh.Trimesh(x['vertices'],x['faces'],process=False);s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];pitch=1/1024;start=time.time()
 if (out/'raw.npz').exists():raise RuntimeError('Final output already exists')
 if not (out/'filled_voxels.npz').exists():
  lower=np.floor(m.bounds[0]/pitch)*pitch-4*pitch;shape=np.ceil((m.bounds[1]-lower)/pitch).astype(int)+4;votes=np.zeros(tuple(shape),np.uint8);valid_votes=np.zeros(tuple(shape),np.uint8);definite_outside=np.zeros(tuple(shape),bool);intersector=RayMeshIntersector(m);axis_stats=[]
  for axis in range(3):
   other=[i for i in range(3) if i!=axis];u,v=np.meshgrid(lower[other[0]]+(np.arange(shape[other[0]])+.5)*pitch,lower[other[1]]+(np.arange(shape[other[1]])+.5)*pitch,indexing='ij');nr=u.size;na=int(shape[axis]);origins=np.zeros((nr,3));origins[:,other[0]]=u.ravel();origins[:,other[1]]=v.ravel();origins[:,axis]=lower[axis]-pitch;dirs=np.zeros_like(origins);dirs[:,axis]=1
   print('parity axis',axis,'grid',shape,'rays',nr,flush=True);hit,ir,_=intersector.intersects_location(origins,dirs,multiple_hits=True);counts=np.bincount(ir,minlength=nr);odd=counts%2!=0;axis_stats.append({'axis':axis,'rays':nr,'odd_crossing_columns':int(odd.sum()),'hits':len(hit)})
   events=np.zeros((nr,na+1),bool);zi=np.clip(np.ceil((hit[:,axis]-lower[axis])/pitch-.5).astype(int),0,na);np.logical_xor.at(events,(ir,zi),True);grid=(np.cumsum(events[:,:na],axis=1,dtype=np.uint8)&1);grid[odd]=0;grid=grid.reshape((int(shape[other[0]]),int(shape[other[1]]),na));votes+=np.moveaxis(grid,-1,axis);valid_plane=(~odd).reshape(int(shape[other[0]]),int(shape[other[1]]));clear_plane=(counts==0).reshape(valid_plane.shape);valid_votes+=np.moveaxis(np.broadcast_to(valid_plane[...,None],(*valid_plane.shape,na)),-1,axis);definite_outside|=np.moveaxis(np.broadcast_to(clear_plane[...,None],(*clear_plane.shape,na)),-1,axis);del events,grid,hit,ir,u,v,origins,dirs;gc.collect();print(axis_stats[-1],flush=True)
  disagreed=int(((votes==1)|(votes==2)).sum());filled=(votes>0)&(votes*2>=valid_votes)&(~definite_outside);pre=int(filled.sum());del votes,valid_votes,definite_outside;gc.collect();filled=binary_closing(filled,structure=generate_binary_structure(3,1),iterations=1);full=int(filled.sum())
  stats={'source_sha256':digest(src),'pitch_native':pitch,'pitch_mm':pitch*s,'shape':shape.tolist(),'lower':lower.tolist(),'axes':axis_stats,'disagreement_voxels':disagreed,'majority_material_voxels':pre,'after_one_voxel_seam_closing':full,'method':'majority of valid even-crossing axes; odd columns abstain; inside wins ties; any zero-crossing column vetoes inside','closing_iterations':1,'closing_connectivity':6,'GT_B_or_image_pose_used':False,'source_is_pre_remesh':True}
  np.savez_compressed(out/'filled_voxels.npz',packed=np.packbits(filled.ravel()),shape=shape,lower=lower);save_json(out/'voxelization.json',stats);print('voxel stage complete',stats,flush=True)
 else:
  v=np.load(out/'filled_voxels.npz');shape=v['shape'];lower=v['lower'];filled=np.unpackbits(v['packed'],count=int(np.prod(shape))).reshape(tuple(shape)).astype(bool);stats=read_json(out/'voxelization.json')
 sys.path.insert(0,str(ROOT.parent/'repair_vendor'));from skimage.measure import marching_cubes
 print('marching cubes',flush=True);v,f,_,_=marching_cubes(filled,level=.5,spacing=(pitch,pitch,pitch),allow_degenerate=False);del filled;v+=lower+.5*pitch;mesh=trimesh.Trimesh(v,f,process=False)
 if mesh.volume<0:mesh.invert()
 obj=manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.array(mesh.vertices,np.float32),tri_verts=np.array(mesh.faces,np.uint32)))
 if obj.status()!=manifold3d.Error.NoError:raise RuntimeError(str(obj.status()))
 obj=obj.simplify(pitch*.1);y=obj.to_mesh();result=trimesh.Trimesh(y.vert_properties[:,:3],y.tri_verts,process=False);top=topology(result);print('new topology',top,flush=True)
 assert top['is_volume'] and not top['boundary_edges'] and not top['nonmanifold_edges']
 # Verify boolean difference and intersection without choosing a mating interface.
 box=trimesh.creation.box(extents=result.extents*4);axis=int(np.argmax(result.extents));c=result.bounds.mean(0);c[axis]+=box.extents[axis]/2;box.apply_translation(c);cut=trimesh.boolean.difference([result,box],engine='manifold');removed=trimesh.boolean.intersection([result,box],engine='manifold');err=abs(cut.volume+removed.volume-result.volume)/result.volume
 assert cut.is_volume and removed.is_volume and err<1e-4
 np.savez_compressed(out/'raw.npz',vertices=result.vertices,faces=result.faces);deliver=result.copy();deliver.apply_scale(s*.001);deliver.export(ROOT/'models/A_solid_repaired_v2.glb');reload=trimesh.load(ROOT/'models/A_solid_repaired_v2.glb',force='mesh',process=False);assert reload.is_volume
 info={'status':'material_repair_candidate','method':'1024-grid valid-axis parity vote on pre-remesh mesh; odd axes abstain, inside wins ties, zero-hit axis veto; one-voxel seam closure; marching cubes; manifold cleanup','source_sha256':digest(src),'after':top,'exact_zero_area_faces':int((result.area_faces==0).sum()),'fixed_scale_mm_per_model_unit':s,'pitch_mm':pitch*s,'signed_volume_ratio_to_invalid_source_diagnostic_only':float(result.volume/m.volume),'boolean_test':{'difference_valid':bool(cut.is_volume),'intersection_valid':bool(removed.is_volume),'relative_volume_balance_error':float(err)},'voxelization':stats,'seconds':time.time()-start,'GT_B_or_image_pose_used':False,'requires_channel_validation':True,'GLB_units':'metres'};save_json(out/'repair.json',info);save_json(out/'frozen_repair.json',{'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print('MATERIAL_REPAIR_DONE',ROOT.name,flush=True)
if __name__=='__main__':main()
