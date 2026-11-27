"""User-authorized modelling edit: subtract a through cylinder at MM-matched D-face.
Existing cavities are preserved; this is not acceptance of recovered solid single-wall GT.
"""
from common import *
from revision_edit import solid,mesh
from geometry import basis,unit,render,ray_hits
from interfaces import topology
from trimesh.ray.ray_pyembree import RayMeshIntersector
from PIL import Image,ImageDraw,ImageFont
import numpy as np,trimesh,time
from scipy.spatial import cKDTree
OUT=ROOT/'outputs/mm_face_bore_v1';REP=ROOT/'reports/mm_face_bore_v1'

def main():
 isolate_prediction();start=time.time()
 for name,h in read_json(OUT/'frozen_spec.json')['files'].items():assert digest(OUT/name)==h
 spec=read_json(OUT/'bore_spec.json');assert digest(spec['source_solid_mesh'])==spec['source_solid_sha256'];assert digest(spec['source_raw_mesh'])==spec['source_raw_sha256'];r=spec['radius_mm'];a=unit(spec['axis_outward']);o=np.array(spec['center_mm']);P=basis(a);x=np.load(spec['source_solid_mesh']);before=trimesh.Trimesh(x['vertices']*spec['scale_mm_per_unit'],x['faces'],process=False)
 protocol={'purpose':'explicit user-requested through-hole modelling edit on mapped MM side face','target_spec_sha256':digest(OUT/'bore_spec.json'),'diameter_mm':2*r,'center_source':'D-face outer-arc concentricity assumption','cavity_policy':'subtract only; do not fill gaps or require previous single-solid-wall rule','full_cylinder_axial_extent':'candidate mesh min/max along its face normal plus 1 mm','GT_used':False,'assembly_pose_used':False,'not_an_accepted_hidden_interface_reconstruction':True,'simplification_tolerance_mm':1e-6};save_json(OUT/'cut_protocol.json',protocol)
 angle=(np.arange(64)+.271)*2*np.pi/64;dirs=np.cos(angle)[:,None]*P[:,0]+np.sin(angle)[:,None]*P[:,1];offsets=np.vstack([np.zeros((1,3)),1.15*r*dirs]);ray=RayMeshIntersector(before);orig=o+offsets+5*a;hit,ids,_=ray.intersects_location(orig,np.broadcast_to(-a,orig.shape),multiple_hits=False);entry=np.full(65,np.nan);entry[ids]=(hit-o)@a
 if len(ids)!=65 or np.max(abs(entry))>.5:raise RuntimeError('Candidate front face is not supported across entry disk and outer support ring')
 save_json(OUT/'entrance_check.json',{'ray_count':65,'all_hit_designated_front_plane':True,'max_plane_offset_mm':float(np.max(abs(entry))),'no_whole_solid_continuity_claim':True});print('ENTRANCE_CHECK_PASSED',flush=True)
 print('BUILD_MANIFOLD',flush=True);base=solid(before).simplify(1e-6);print('MANIFOLD_READY',base.num_tri(),flush=True);z=(before.vertices-o)@a;lo,hi=float(z.min()-1),float(z.max()+1);T=np.eye(4);T[:3,:3]=P;T[:3,3]=o+a*(lo+hi)/2;cutter=trimesh.creation.cylinder(radius=r,height=hi-lo,sections=512,transform=T);cut_solid=solid(cutter);result=base-cut_solid;after=mesh(result);print('BOOLEAN_DONE',len(after.faces),flush=True)
 top=topology(after)
 if not(top['is_volume'] and top['boundary_edges']==0 and top['nonmanifold_edges']==0):raise RuntimeError('Edited solid topology failed')
 removed=mesh(base ^ cut_solid);dv=removed.vertices-o;rad=np.linalg.norm(dv-np.outer(dv@a,a),axis=1);assert float(rad.max())<=r+1e-4
 base_mesh=mesh(base);delta_volume=float(base_mesh.volume-after.volume);assert abs(delta_volume-removed.volume)<max(1e-3,abs(delta_volume)*1e-7)
 av=after.vertices-o;rr=np.linalg.norm(av-np.outer(av@a,a),axis=1);outside=after.vertices[rr>r+1e-4];outside_d=cKDTree(base_mesh.vertices).query(outside)[0];assert float(outside_d.max())<1e-5
 print("CUT_LOCALITY_VERIFIED",float(rad.max()),float(outside_d.max()),flush=True)
 # Check the full aperture, including exact triangle cross-checks.
 offsets=np.vstack([np.zeros((1,3)),.98*r*dirs]);orig=o+offsets+a*(hi+1);hit,ids,_=RayMeshIntersector(after).intersects_location(orig,np.broadcast_to(-a,orig.shape),multiple_hits=True)
 if len(hit):raise RuntimeError('Some bore-interior axial rays are obstructed after cut')
 for k in [0,1,9,17,25,33,41,49,57]:
  tt=ray_hits(after.vertices,after.faces,orig[k],-a)
  if np.any(tt>0):raise RuntimeError('Exact full-aperture ray check found obstruction')
 # Entrance bore wall: 128 directions in three nearby material sections.
 angles=(np.arange(128)+.271)*2*np.pi/128;directions=np.cos(angles)[:,None]*P[:,0]+np.sin(angles)[:,None]*P[:,1];sections=[1.,5.,10.];ray=RayMeshIntersector(after);walls=[]
 for depth in sections:
  origins=np.broadcast_to(o-a*depth,(128,3));hits,ii,_=ray.intersects_location(origins,directions,multiple_hits=False);dd=np.full(128,np.nan);dd[ii]=np.linalg.norm(hits-origins[ii],axis=1)
  for k in np.flatnonzero(~np.isfinite(dd)|(dd>r+.01)):
   ts=ray_hits(after.vertices,after.faces,origins[k],directions[k]);ts=ts[ts>1e-8]
   if len(ts):dd[k]=ts.min()
  good=np.isfinite(dd)&(abs(dd-r)<.01)
  if not good.all():raise RuntimeError('Entrance bore wall incomplete')
  walls.append({'depth_from_entry_mm':depth,'wall_rays':128,'all_pass':True,'median_diameter_mm':float(np.median(dd)*2),'min_radius_mm':float(dd.min()),'max_radius_mm':float(dd.max())})
 np.savez_compressed(OUT/'A_bored_mm.npz',vertices=after.vertices,faces=after.faces);np.savez_compressed(OUT/'removed_mm.npz',vertices=removed.vertices,faces=removed.faces);portable=mesh(result.simplify(1e-5));portable.apply_scale(.001);model=OUT/'case_061_A_side_bore_60mm.glb';portable.export(model);reload=trimesh.load(model,force='mesh',process=False);assert reload.is_volume and not (reload.area_faces<=0).any();print('EXPORTED',model,flush=True)
 # Display face in its D-profile frame; oblique view retains actual generated body thickness.
 R=np.eye(3);R[:2,:2]=spec['face']['rotation_2d'];C=P@R;e1,e2,normal=C.T
 views={'front':C};camdir=unit(normal+.25*e1+.17*e2);u=unit(e1-camdir*np.dot(e1,camdir));views['oblique']=np.column_stack([u,np.cross(camdir,u),camdir]);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
 for name,C in views.items():
  q=before.vertices@C;center=C@((q.min(0)+q.max(0))/2);span=float(max(np.ptp(q[:,:2],axis=0))*1.16);camera={'frame':C,'center_mm':center,'span_mm':span,'resolution':640};sheet=Image.new('RGB',(1280,700),'white');d=ImageDraw.Draw(sheet)
  for j,(label,m) in enumerate([('Before',before),('After: actual 60 mm through bore',after)]):
   im,_,_=render(m.vertices,m.faces,camera);Image.fromarray(im).save(REP/(name+('_before.png' if j==0 else '_after.png')));sheet.paste(Image.fromarray(im),(640*j,45));d.text((640*j+12,12),label,font=font,fill='black')
  sheet.save(REP/(name+'_comparison.jpg'),quality=95)
 record={'status':'user_requested_through_bore_completed','model':str(model),'model_units':'metres','spec':spec,'topology':top,'front_plane_check':read_json(OUT/'entrance_check.json'),'through_rays_clear':65,'exact_through_ray_crosschecks':9,'entrance_bore_walls':walls,'removed_volume_mm3':float(removed.volume),'removed_volume_fraction':float(removed.volume/mesh(base).volume),'all_removed_vertices_within_cutter':True,'outside_cut_vertex_displacement_max_mm':float(outside_d.max()),'removed_volume_matches_difference':True,'removed_volume_method':'direct base/cylinder intersection avoids repeated coincident-surface subtraction','maximum_removed_radius_mm':float(rad.max()),'cutter_axial_interval_mm':[lo,hi],'seconds':time.time()-start,'original_source_hashes_unchanged':digest(spec['source_solid_mesh'])==spec['source_solid_sha256'] and digest(spec['source_raw_mesh'])==spec['source_raw_sha256'],'GLB_reload_passed':True,'MM_target_correspondence':'contour and size rule; no deformation of mesh or calibrated global pose claim','original_internal_cavities_preserved':True,'no_GT_used':True,'true_hole_location_verified':False,'single_wall_hidden_interface_reconstruction_passed':False,'assembly_solved':False};save_json(OUT/'result.json',record);save_json(OUT/'frozen_result.json',{'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='frozen_result.json'}});print('COMPLETE',flush=True)
if __name__=='__main__':main()
