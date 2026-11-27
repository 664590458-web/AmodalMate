"""B-driven additive bore resize in existing A-local ROI hypotheses; no GT or image pose."""
from common import *
from geometry import unit,basis
from interfaces import topology
from edit_localized_interface import radial_check as legacy_radial_check
from trimesh.ray.ray_pyembree import RayMeshIntersector
import numpy as np,trimesh,manifold3d as md

def solid(m):
 o=md.Manifold(md.Mesh64(np.asarray(m.vertices,np.float64),np.asarray(m.faces,np.uint64)))
 if o.status()!=md.Error.NoError:raise ValueError(str(o.status()))
 return o

def mesh(o):
 z=o.to_mesh64();return trimesh.Trimesh(z.vert_properties[:,:3],z.tri_verts,process=False)

def support_body(m,c,r,pitch):
 a=unit(c['axis']);P=basis(a);origin=np.array(c['origin_mm']);lo,hi=c['wall_intervals_mm'][0];mid=(lo+hi)/2;count=256;angle=np.arange(count)*2*np.pi/count;dirs=np.cos(angle)[:,None]*P[:,0]+np.sin(angle)[:,None]*P[:,1];ray=RayMeshIntersector(m)
 # Estimate an outer collar radius from the existing local bore, never from hidden A truth.
 seeds=np.concatenate([np.broadcast_to(origin+a*t,(count,3)) for t in np.linspace(lo+.05*(hi-lo),hi-.05*(hi-lo),9)]);hit,idx,_=ray.intersects_location(seeds,np.tile(dirs,(9,1)),multiple_hits=False);d=np.full(len(seeds),np.nan);d[idx]=np.linalg.norm(hit-seeds[idx],axis=1)
 if np.mean(np.isfinite(d)&(d<2*r))<.99:raise ValueError('Local wall not sufficiently supported')
 outer=max(float(np.nanmax(d)),r)+2*pitch
 # Sample exterior front/back material boundaries at the collar perimeter.
 z=(m.vertices-origin)@a;start=float(z.min()-np.linalg.norm(m.extents));seeds=origin+outer*dirs+a*start;hit,idx,_=ray.intersects_location(seeds,np.broadcast_to(a,seeds.shape),multiple_hits=True);ts=(hit-origin)@a;lows=[];highs=[]
 for i in range(count):
  zz=np.unique(np.round(np.sort(ts[idx==i]),9))
  if len(zz)%2:raise ValueError('Odd axial intersections at collar perimeter')
  pairs=[(u,v) for u,v in zip(zz[::2],zz[1::2]) if u<mid<v]
  if len(pairs)!=1:raise ValueError('No unique local material interval at collar perimeter')
  u,v=pairs[0];lows.append(u);highs.append(v)
 lows=np.array(lows);highs=np.array(highs);verts=np.vstack([origin+outer*dirs+lows[:,None]*a,origin+outer*dirs+highs[:,None]*a,origin+a*np.median(lows),origin+a*np.median(highs)]);faces=[]
 for i in range(count):
  j=(i+1)%count;faces.extend([[i,j,count+j],[i,count+j,count+i],[2*count,j,i],[2*count+1,count+i,count+j]])
 body=trimesh.Trimesh(verts,np.array(faces),process=False)
 if body.volume<0:body.invert()
 assert body.is_volume
 return body,{'outer_radius_mm':outer,'local_bore_radial_max_mm':float(np.nanmax(d)),'perimeter_samples':count,'front_depth_range_mm':[float(lows.min()),float(lows.max())],'back_depth_range_mm':[float(highs.min()),float(highs.max())],'median_endpoints_mm':[float(np.median(lows)),float(np.median(highs))],'cap_assumption':'piecewise planar caps interpolated from generated exterior at collar perimeter; no GT surface fill'},a,origin

def radial_check(mesh,c,r):
 # Direct float64 intersections avoid Embree edge-hit ambiguity.
 a=unit(c['axis']);o=np.array(c['origin_mm']);P=basis(a)
 lo,hi=c['wall_intervals_mm'][0];theta=(np.arange(128)+.271)*2*np.pi/128
 dirs=np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1]
 q=mesh.vertices-o;z=q@a;rad=np.linalg.norm(q-z[:,None]*a,axis=1)
 take=(rad[mesh.faces].min(1)<r+.3)&(rad[mesh.faces].max(1)<r+.6)
 tri=mesh.vertices[mesh.faces[take]];v0=tri[:,0];e1=tri[:,1]-v0;e2=tri[:,2]-v0
 distances=[]
 for zz in np.linspace(lo+.2*(hi-lo),hi-.2*(hi-lo),3):
  origin=o+a*zz;tv=origin-v0;qv=np.cross(tv,e1)
  for d in dirs:
   pv=np.cross(np.broadcast_to(d,e2.shape),e2);det=np.einsum('ij,ij->i',e1,pv)
   valid=np.abs(det)>1e-14;inv=np.zeros_like(det);inv[valid]=1/det[valid]
   u=np.einsum('ij,ij->i',tv,pv)*inv;v=(qv@d)*inv;t=np.einsum('ij,ij->i',e2,qv)*inv
   valid &= (u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>0)&(t<2*r)
   distances.append(float(t[valid].min()) if valid.any() else np.nan)
 x=np.array(distances);good=x[np.isfinite(x)]
 return {'method':'float64 direct ray triangle, angular offset .271 samples','sections':3,'rays_per_section':128,'wall_hit_fraction':float(np.isfinite(x).mean()),'median_radius_mm':float(np.median(good)),'min_radius_mm':float(good.min()),'max_radius_mm':float(good.max())}

def main():
 isolate_prediction();out=ROOT/'outputs/regional_bore_resize_v3';out.mkdir(exist_ok=False);prior=ROOT/'outputs/regional_interface_check_v1';frozen=read_json(prior/'frozen_final.json')
 for n,h in frozen['files'].items():assert digest(prior/n)==h
 checks=read_json(prior/'checks.json');transfer=read_json(ROOT/'outputs/roi_surface_v1/geometry_transfer.json');s=transfer['scale_mm_per_model_unit'];src=Path(transfer['source_mesh']);assert digest(src)==transfer['source_mesh_sha256'];pitch=read_json(ROOT/'outputs/solid_repair_final/repair.json')['pitch_mm'];r=read_json(ROOT/'inputs/B_fit.json')['radius_mm']
 def guard(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve()
   if p.name in ['fit.json','observation_only.json','regions.json','camera.json'] or p.suffix.lower() in ['.png','.jpg']:raise PermissionError('Bore editing may not read image pose or imagery')
 sys.addaudithook(guard)
 protocol={'date':'2026-10-18','user_requested_additive_shrink':True,'formula':'(A union local supported collar body) difference B-radius cylinder','target_radius_mm':r,'clearance_mm':0,'axis_and_origin':'existing A-local fitted cylinder, unchanged','collar_radius':'max radial wall distance across9 sections x256 rays plus2 repair voxels','axial_extent':'material interval containing local wall midpoint at each collar-perimeter ray','caps':'interpolation of generated local exterior only','hypotheses':'both existing ROI correspondences retained; no GT ranking','cut_sections':256,'GT_used':False,'image_pose_or_B_global_position_used':False,'new_inference':False};save_json(out/'protocol.json',protocol)
 x=np.load(src);m=trimesh.Trimesh(x['vertices']*s,x['faces'],process=False);base=solid(m);rows=[]
 for rec in checks['records']:
  hid=rec['id'];sub=out/hid;sub.mkdir();t=time.time();c=rec['local_candidates'][0];body,info,a,origin=support_body(m,c,r,pitch);print('SUPPORT',hid,json.dumps(info),flush=True);T=np.eye(4);T[:3,:3]=basis(a);T[:3,3]=origin+a*np.mean(info['median_endpoints_mm']);height=max(info['back_depth_range_mm'])-min(info['front_depth_range_mm'])+4*pitch;cut=trimesh.creation.cylinder(radius=r,height=height,sections=256,transform=T);repaired=(base+solid(body))-solid(cut);result=mesh(repaired);np.savez_compressed(sub/'candidate_mm.npz',vertices=result.vertices,faces=result.faces);top=topology(result);print('TOPOLOGY',top,'MD',repaired.status(),flush=True);assert top['is_volume'] and top['boundary_edges']==0 and top['nonmanifold_edges']==0;added=mesh(repaired-base);removed=mesh(base-repaired);print('DELTA',len(added.faces),added.is_volume,added.volume,removed.volume,flush=True);assert len(added.faces)>0 and added.is_volume;after=radial_check(result,c,r);print('RADIAL',after,flush=True);assert after['wall_hit_fraction']==1 and abs(after['median_radius_mm']-r)<.002
  # Through-bore probes, including offsets close to the desired bore wall.
  theta=np.arange(32)*2*np.pi/32;P=basis(a);offsets=np.vstack([np.zeros((1,3)),.98*r*(np.cos(theta)[:,None]*P[:,0]+np.sin(theta)[:,None]*P[:,1])]);z=(result.vertices-origin)@a;starts=origin+offsets+a*(z.min()-1);blocked=RayMeshIntersector(result).intersects_any(starts,np.broadcast_to(a,starts.shape));assert not blocked.any()
  for name,obj in [('mesh_mm',result),('added_material_mm',added),('removed_material_mm',removed)]:np.savez_compressed(sub/(name+'.npz'),vertices=obj.vertices,faces=obj.faces)
  g=result.copy();g.apply_scale(.001);g.export(sub/'A_resized.glb');reload=trimesh.load(sub/'A_resized.glb',force='mesh',process=False);assert reload.is_volume
  delta=abs(result.volume-m.volume-(added.volume-removed.volume));assert delta<1e-5
  row={'id':hid,'status':'generated_pending_spatial_validation','before':rec['measurement'],'after':after,'fixed_axis':a.tolist(),'fixed_origin_mm':origin.tolist(),'target_diameter_mm':2*r,'support':info,'topology':top,'zero_area_faces':int((result.area_faces==0).sum()),'GLB_zero_area_faces':int((reload.area_faces==0).sum()),'added_volume_mm3':float(added.volume),'removed_volume_mm3':float(removed.volume),'volume_balance_error_mm3':float(delta),'through_rays_clear':int((~blocked).sum()),'through_rays_total':len(blocked),'model':str(sub/'A_resized.glb'),'mesh':str(sub/'mesh_mm.npz'),'GLB_units':'metres','seconds':time.time()-t,'GT_used':False,'assembly_pose_known':False};save_json(sub/'result.json',row);rows.append(row);print('RESIZED',hid,json.dumps({k:row[k] for k in ['after','added_volume_mm3','removed_volume_mm3','zero_area_faces','GLB_zero_area_faces']}),flush=True)
 save_json(out/'prediction.json',{'rows':rows,'source_mesh_sha256':digest(src),'protocol':protocol,'unique_correspondence_proven':False,'B_changes_geometry_after_generation':True});save_json(out/'frozen_prediction.json',{'files':{str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}});print('RESIZE_DONE',flush=True)
if __name__=='__main__':main()
