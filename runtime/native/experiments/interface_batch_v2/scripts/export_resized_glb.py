"""Stable float32 GLB export, preserving the float64 Boolean prediction."""
from common import *
from interfaces import topology
from resize_regional_bore import solid,mesh,radial_check
import numpy as np,trimesh

def clean_export(sub,c,r):
 x=np.load(sub/'mesh_mm.npz');m=trimesh.Trimesh(x['vertices'],x['faces'],process=False)
 # Quantize to actual GLB positions first, weld exact duplicates, remove collapsed faces.
 q=(m.vertices*.001).astype(np.float32)
 v,inverse=np.unique(q,axis=0,return_inverse=True);f=inverse[m.faces]
 keep=(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,2]!=f[:,0]);f=f[keep]
 g=trimesh.Trimesh(v,f,process=False);top=topology(g);zero=int((g.area_faces==0).sum())
 print('EXACT_WELD',sub.name,top,'zero',zero,flush=True)
 method='exact_float32_vertex_weld_and_collapsed_face_removal';tol=0.
 if zero or not top['is_volume'] or top['boundary_edges'] or top['nonmanifold_edges']:
  tol=1e-5;g=mesh(solid(m).simplify(tol));g.apply_scale(.001);method='manifold_simplify_1e-5mm_before_float32_export'
 path=sub/'A_resized_portable.glb';g.export(path);g=trimesh.load(path,force='mesh',process=False);top=topology(g);zero=int((g.area_faces==0).sum());print('RELOAD',top,zero,flush=True)
 assert top['is_volume'] and not top['boundary_edges'] and not top['nonmanifold_edges'] and zero==0
 g.apply_scale(1000);radial=radial_check(g,c,r);assert radial['wall_hit_fraction']==1 and abs(radial['median_radius_mm']-r)<.002
 return {'method':method,'simplification_tolerance_mm':tol,'topology':top,'zero_area_faces':zero,'radial':radial,'path':str(path),'sha256':digest(path)}

def main():
 isolate_prediction();out=ROOT/'outputs/regional_bore_resize_v3';frozen=read_json(out/'frozen_prediction.json')
 for n,h in frozen['files'].items():assert digest(out/n)==h
 pred=read_json(out/'prediction.json');checks=read_json(ROOT/'outputs/regional_interface_check_v1/checks.json');results=[]
 for row,rec in zip(pred['rows'],checks['records']):
  assert row['id']==rec['id'];result=clean_export(out/row['id'],rec['local_candidates'][0],row['target_diameter_mm']/2);result['id']=row['id'];results.append(result)
 save_json(out/'portable_exports.json',{'records':results,'original_prediction_frozen_sha256':digest(out/'frozen_prediction.json')})
if __name__=='__main__':main()
