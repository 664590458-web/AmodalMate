import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def unit(a):
 a=np.asarray(a,float);return a/max(np.linalg.norm(a),1e-15)
def xyz(d):return np.array([d[k] for k in 'xyz'],float)
def transform(d):return np.column_stack([xyz(d[k+'_axis']) for k in 'xyz']),xyz(d['origin'])
def basis(a):
 a=unit(a);u=unit(np.cross(np.eye(3)[np.argmin(abs(a))],a));return np.column_stack([u,np.cross(a,u),a])
def load_obj(p):
 v=[];f=[];labels=[];label=-1
 for line in open(p):
  t=line.split()
  if not t:continue
  if t[0]=='v':v.append(list(map(float,t[1:4])))
  elif t[:2]==['g','face']:label=int(t[2])
  elif t[0]=='f':
   ids=[int(x.split('/')[0])-1 for x in t[1:]]
   for k in range(1,len(ids)-1):f.append([ids[0],ids[k],ids[k+1]]);labels.append(label)
 return np.array(v,float),np.array(f,np.int32),np.array(labels,np.int32)
@njit(cache=True)
def raster(p,f,colors,n):
 rgb=np.full((n,n,3),255,np.uint8);depth=np.full((n,n),-1e30);ids=np.full((n,n),-1,np.int32)
 for i in range(len(f)):
  q=p[f[i]];x0,y0,z0=q[0];x1,y1,z1=q[1];x2,y2,z2=q[2]
  den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
  if abs(den)<1e-10:continue
  for y in range(max(0,int(np.floor(min(y0,y1,y2)))),min(n-1,int(np.ceil(max(y0,y1,y2))))+1):
   for x in range(max(0,int(np.floor(min(x0,x1,x2)))),min(n-1,int(np.ceil(max(x0,x1,x2))))+1):
    a=((y1-y2)*(x+.5-x2)+(x2-x1)*(y+.5-y2))/den;b=((y2-y0)*(x+.5-x2)+(x0-x2)*(y+.5-y2))/den;c=1-a-b
    if min(a,b,c)<-1e-7:continue
    z=a*z0+b*z1+c*z2
    if z>depth[y,x]:depth[y,x]=z;ids[y,x]=i;rgb[y,x]=colors[i]
 return rgb,ids,depth

def render(v,f,camera,n=None,color=(150,169,188)):
 C=np.asarray(camera['frame']);center=np.asarray(camera['center_mm']);span=camera['span_mm'];n=n or camera['resolution']
 q=(v-center)@C;pixels=q.copy();pixels[:,0]=q[:,0]/span*n+n/2;pixels[:,1]=n/2-q[:,1]/span*n
 tri=v[f];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-15)
 light=unit(C@unit([-.4,.55,1]));intensity=.35+.6*np.abs(norm@light)
 colors=np.clip(intensity[:,None]*np.array(color),0,255).astype(np.uint8)
 return raster(pixels,f.astype(np.int32),colors,int(n))

def fit_cylinder(points):
 points=np.asarray(points,float);cent=points.mean(0);_,axes=np.linalg.eigh(np.cov((points-cent).T));best=None
 for init in axes.T:
  P=basis(init);q=(points-cent)@P
  A=np.column_stack([2*q[:,0],2*q[:,1],np.ones(len(q))]);sol=np.linalg.lstsq(A,(q[:,:2]**2).sum(1),rcond=None)[0]
  rad=np.sqrt(max(sol[2]+sol[0]**2+sol[1]**2,1e-9));origin=cent+P[:,:2]@sol[:2]
  # Optimize orientation and a reference point; translation along axis is immaterial.
  def unpack(x):return unit(Rotation.from_rotvec(x[:3]).apply(init)),x[3:6],np.exp(x[6])
  def residual(x):
   a,o,r=unpack(x);d=points-o;return np.linalg.norm(d-np.outer(d@a,a),axis=1)-r
  result=least_squares(residual,np.r_[np.zeros(3),origin,np.log(rad)],max_nfev=300)
  a,o,r=unpack(result.x);error=float(np.sqrt(np.mean(residual(result.x)**2)))
  if best is None or error<best[0]:best=(error,a,o,r)
 error,a,o,r=best;a=a if a[np.argmax(abs(a))]>=0 else -a;o=o+a*np.dot(cent-o,a)
 along=(points-o)@a
 return {'axis':a.tolist(),'origin_mm':o.tolist(),'radius_mm':float(r),'diameter_mm':float(2*r),'radial_rmse_mm':error,'endpoints_mm':(o+np.array([along.min(),along.max()])[:,None]*a).tolist()}

def ray_hits(v,f,origin,direction):
 a=unit(direction);t=v[f];e1=t[:,1]-t[:,0];e2=t[:,2]-t[:,0];h=np.cross(a,e2);det=np.sum(e1*h,axis=1);good=abs(det)>1e-10
 t=t[good];e1=e1[good];e2=e2[good];h=h[good];det=det[good];s=origin-t[:,0];u=np.sum(s*h,axis=1)/det;q=np.cross(s,e1);w=q@a/det;dist=np.sum(e2*q,axis=1)/det
 hits=np.sort(dist[(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)])
 return hits[np.r_[True,np.diff(hits)>1e-5]] if len(hits) else hits
