"""Project the actual boot surfaces for close-up margin checks before rendering."""
from pathlib import Path
import sys,math,json,numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

def projection(x,camera,aspect):
 yaw,e=np.radians([camera['yaw'],camera['elevation']])
 d,span=camera['distance'],camera['height']
 aim=np.array(camera['focus'])
 right=np.array([np.cos(yaw),-np.sin(yaw),0])
 travel=np.array([np.sin(yaw),np.cos(yaw),0])
 h=np.array([0,0,1]);up=travel*np.sin(e)+h*np.cos(e)
 forward=travel*np.cos(e)-h*np.sin(e)
 q=x-aim
 return .5+(q@np.stack([right/aspect,-up]).T)*(d/span)/(d+q@forward)[:,None]
def margins(plan,a,b,aspect=816/1080):
 data=json.loads(Path(plan).read_text())
 shots=data['shots'];poses={}
 with np.load('model/surfaces.npz')as f:
  boots=[f['Foot'+k]for k in ('R','L')]
  boots=[x[ConvexHull(x).vertices]*.00185 for x in boots]
 edges=[]
 for shot in shots[a:b]:
  k=shot['source']
  if k not in poses:poses[k]=np.load(k)['state']
  state=poses[k][shot['index']]
  pixels=[]
  for ii,row in enumerate([4,9]):
   z=state[row]
   coords=Rotation.from_quat(z[[4,5,6,3]]).apply(boots[ii])+z[:3]
   pixels.append(projection(coords,shot['camera'],aspect))
  coords=np.concatenate(pixels)
  edges.append(np.r_[coords.min(0),1.-coords.max(0)])
 edges=np.array(edges)
 print('BOOTS L/T/R/B',np.round(edges.min(0),4),'worst frames',edges.argmin(0)+a)
 return edges
if __name__=='__main__':margins(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
