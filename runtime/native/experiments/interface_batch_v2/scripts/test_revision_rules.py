"""Analytic fixtures verify new-hole editing and double-wall gap preservation; no experiment GT."""
from revision_edit import drill,solid,mesh,ray_intervals
from revision_geometry import round_supports
from common import save_json,ROOT
import numpy as np,trimesh

rows=[];c={'axis':[0,0,1],'origin_mm':[0,0,0]};r=2.5
single=trimesh.creation.cylinder(radius=8,height=10,sections=256)
y,removed,checks=drill(single,c,r,1)
assert checks['through_rays_clear']==65 and checks['topology']['is_volume']
assert abs(float(removed.volume)/(np.pi*r*r*10)-1)<1e-4
rows.append({'test':'closed single support -> new through bore','passed':True})
parts=[]
for z in [-5,5]:
 p=trimesh.creation.cylinder(radius=8,height=3,sections=256);p.apply_translation([0,0,z]);parts.append(solid(p))
double=mesh(parts[0]+parts[1]);y,removed,checks=drill(double,c,r,2);after=mesh(y)
intervals=ray_intervals(after,np.zeros(3),np.array([0,0,1]),np.array([[5.,0,0]]))[0]
assert len(intervals)==2 and abs(intervals[1][0]-intervals[0][1]-7)<1e-6
assert abs(float(removed.volume)/(np.pi*r*r*6)-1)<1e-4
rows.append({'test':'two supports -> coaxial bores; original7mm gap unchanged','passed':True})
try:drill(single,c,r,2)
except ValueError:rows.append({'test':'missing second support must reject two-wall editing','passed':True})
else:raise AssertionError('wrong wall count was accepted')
found,_=round_supports(trimesh.creation.box([20,20,5]),r)
assert not found
rows.append({'test':'plain box cannot supply external circular support axis','passed':True})
found,_=round_supports(single,r)
assert any(abs(np.array(v['axis'])@[0,0,1])>.99 and abs(v['outer_radius_mm']-8)<.1 for v in found)
rows.append({'test':'round support supplies axis without an existing bore','passed':True})
save_json(ROOT.parent/'reports/rule_revision_v1/synthetic_rule_checks.json',{'tests':rows,'uses_experiment_ground_truth':False});print(rows)
