from interfaces import detect,topology
import trimesh,numpy as np

def fixture(double=False,hole=True):
 plates=[]
 for z in ([-2,2] if double else [0]):
  m=trimesh.creation.box(extents=[12,9,1.2]);m.apply_translation([0,0,z]);plates.append(m)
 # A side bridge joins the double-wall fixture without filling its central gap.
 if double:
  b=trimesh.creation.box(extents=[1,9,5.2]);b.apply_translation([-5.5,0,0]);plates.append(b)
 m=trimesh.boolean.union(plates,engine='manifold')
 if hole:
  c=trimesh.creation.cylinder(radius=1,height=8,sections=128);c.apply_translation([2,1,0]);m=trimesh.boolean.difference([m,c],engine='manifold')
 return m
for double in [False,True]:
 m=fixture(double);found,_=detect(m,1.05,2 if double else 1)
 assert any(x['matches_requested_class'] and np.linalg.norm(np.array(x['origin_mm'])[:2]-[2,1])<.2 for x in found),(double,found)
 print('PASS local off-center cylinder',double,len(found),flush=True)
m=fixture(False,False);found,_=detect(m,1.05,1);assert not found;print('PASS no hole evidence -> no center fallback',flush=True)
