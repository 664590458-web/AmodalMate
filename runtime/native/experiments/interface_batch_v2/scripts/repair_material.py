from common import *
from interfaces import topology
import numpy as np,trimesh,manifold3d,gc
from scipy.ndimage import binary_closing,binary_fill_holes,generate_binary_structure
from trimesh.ray.ray_pyembree import RayMeshIntersector

def main():
 isolate_prediction(block_b=True);out=ROOT/'outputs/material_repair_v1';out.mkdir(exist_ok=True);src=ROOT/'outputs/topology_repair_v2/raw.npz';x=np.load(src);m=trimesh.Trimesh(x['vertices'],x['faces'],process=False);s=read_json(ROOT/'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit'];pitch=1/1024;start=time.time()
 if (out/'raw.npz').exists():raise RuntimeError('Final output already exists')
 if not (out/'filled_voxels.npz').exists():
  lower=np.floor(m.bounds[0]/pitch)*pitch-4*pitch;shape=(np.ceil((m.bounds[1]-lower)/pitch).astype(int)+4);nx,ny,nz=shape;xx,yy=np.meshgrid(lower[0]+(np.arange(nx)+.5)*pitch,lower[1]+(np.arange(ny)+.5)*pitch,indexing='ij');origins=np.column_stack([xx.ravel(),yy.ravel(),np.full(nx*ny,lower[2]-pitch)]);dirs=np.zeros_like(origins);dirs[:,2]=1
  print('voxel grid',shape,'pitch_mm',pitch*s,'rays',len(origins),flush=True)
  hit,ir,_=RayMeshIntersector(m).intersects_location(origins,dirs,multiple_hits=True);counts=np.bincount(ir,minlength=len(origins));odd=int((counts%2!=0).sum());print('ray intersections',len(hit),'odd columns',odd,flush=True)
  if odd>max(20,.001*len(origins)):raise RuntimeError('Too many odd ray crossings for parity voxelization')
  events=np.zeros((nx*ny,nz+1),bool);zi=np.clip(np.ceil((hit[:,2]-lower[2])/pitch-.5).astype(int),0,nz);np.logical_xor.at(events,(ir,zi),True);del hit,ir,origins,dirs,xx,yy
  volume=(np.cumsum(events[:,:nz],axis=1,dtype=np.uint8)&1).astype(bool).reshape(tuple(shape));del events;gc.collect();thin=int(volume.sum());st=generate_binary_structure(3,1)
  # One voxel closing repairs sampling-scale seams; exterior-connected cavities stay open.
  volume=binary_closing(volume,structure=st,iterations=1);closed=int(volume.sum());print('fill enclosed material',thin,closed,flush=True);filled=binary_fill_holes(volume,structure=st);full=int(filled.sum());del volume;gc.collect()
  stats={'source_sha256':digest(src),'pitch_native':pitch,'pitch_mm':pitch*s,'shape':shape.tolist(),'lower':lower.tolist(),'rays_odd_crossings':odd,'thin_shell_voxels':thin,'after_one_voxel_closing':closed,'filled_material_voxels':full,'material_to_thin_volume_ratio':full/max(thin,1),'closing_iterations':1,'closing_connectivity':6,'fill_policy':'fill only enclosed complement; keep exterior-connected channels','GT_B_or_image_pose_used':False}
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
 np.savez_compressed(out/'raw.npz',vertices=result.vertices,faces=result.faces);deliver=result.copy();deliver.apply_scale(s*.001);deliver.export(ROOT/'models/A_material_repaired.glb');reload=trimesh.load(ROOT/'models/A_material_repaired.glb',force='mesh',process=False);assert reload.is_volume
 info={'status':'material_repair_candidate','method':'1024-grid parity voxelization; one-voxel seam closure; enclosed-void fill; marching cubes; manifold cleanup','source_sha256':digest(src),'after':top,'exact_zero_area_faces':int((result.area_faces==0).sum()),'fixed_scale_mm_per_model_unit':s,'pitch_mm':pitch*s,'filled_to_shell_volume_ratio':float(result.volume/m.volume),'boolean_test':{'difference_valid':bool(cut.is_volume),'intersection_valid':bool(removed.is_volume),'relative_volume_balance_error':float(err)},'voxelization':stats,'seconds':time.time()-start,'GT_B_or_image_pose_used':False,'requires_channel_validation':True,'GLB_units':'metres'};save_json(out/'repair.json',info);save_json(out/'frozen_repair.json',{'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}});print('MATERIAL_REPAIR_DONE',ROOT.name,flush=True)
if __name__=='__main__':main()
