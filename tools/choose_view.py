"""Camera tracks for an existing physical take. No control or body edits."""
import numpy as np,json,sys,math
from pathlib import Path
def head_center(z):
 w,x,y,v=z[:,1,3:7].T
 return z[:,1,:3]+np.stack((2.*(x*v+w*y),2.*(y*v-w*x),1.-2.*(x*x+y*y)),axis=1)*.477
def smooth(x,sigma):
 r=round(3*sigma);p=np.arange(-r,r+1);kernel=np.exp(-.5*(p/sigma)**2);kernel/=kernel.sum()
 return np.apply_along_axis(lambda y:np.convolve(np.pad(y,(r,r),mode='edge'),kernel,mode='valid'),0,x)
def track(z,yaw=54.,end_yaw=None,height=2.30,dist=5.9,elev=6.,ahead=.16,kind='full',roll=False,offset=0.,sigma=7):
 n=len(z);head=head_center(z);hip=z[:,0,:3].copy()
 top=np.maximum.reduce([head[:,2]+.15,z[:,[4,9],2].max(1)+.238,z[:,:,2].max(1)+.16])
 ctrl=.33*head+.47*hip+.1*z[:,4,:3]+.1*z[:,9,:3]
 fr=np.arange(n);curve=.5-.5*np.cos(np.pi*fr/max(n-1,1))
 yaws=np.linspace(yaw,yaw,n)if end_yaw is None else yaw+curve*(end_yaw-yaw)
 xs=smooth(ctrl,sigma);anchor=xs.copy();anchor[:,2]=0.
 if kind=='full':
  xs[:,2]=.916
  if roll:
   buffered=np.maximum.reduce([np.pad(top,8,mode='edge')[q:q+n] for q in range(17)])
   soft=smooth(np.clip((buffered-.78)/1.02,0,1),6)
   xs[:,2]=.466+.46*soft
   height=np.asarray(height)-.61*(1-soft)
  xs[:,1]-=ahead
 if kind=='boots':
  xs=smooth(hip,sigma);xs[:,2]=.39;xs[:,1]-=.08
 if kind=='chest':
  xs=smooth(.55*hip+.45*head,sigma);xs[:,2]+=.09
 if kind=='face':
  xs=smooth(head,max(sigma*.32,1));xs[:,2]-=.035
 if kind=='settled':
  xs[:,2]=.47
 right=np.stack((np.cos(np.radians(yaws)),-np.sin(np.radians(yaws)),np.zeros(n)),axis=1)
 xs+=right*offset
 def anyshape(v):return np.broadcast_to(v,(n,))
 return [dict(focus=f.tolist(),anchor=a.tolist(),yaw=float(y),height=float(h),distance=float(d),elevation=float(e))for f,a,y,h,d,e in zip(xs,anchor,yaws,anyshape(height),anyshape(dist),anyshape(elev))]
def segment(path,start=None,end=None,**kw):
 with np.load(path)as src:z=src['state']
 views=track(z,**kw)
 return [dict(source=path,index=i,camera=views[i])for i in list(range(len(z)))[slice(start,end)]]
def pilot():
 items=[]
 def take(path,idx,**kw):
  shots=segment(path,**kw)
  for j in idx:items.append(shots[j])
 take('checks/learn-best.npz',[19,45],yaw=39,end_yaw=54,offset=.24)
 take('checks/learn-best.npz',[74],yaw=69,kind='boots',height=1.06,dist=3.8,elev=1.2)
 take('checks/learn-best.npz',[11],yaw=21,kind='face',height=.698,dist=2.34,elev=2)
 take('checks/shove-180-14.npz',[82,97,111,119,128,134,148,181],yaw=61,end_yaw=74,roll=True,elev=9)
 take('checks/first-rise-training.npz',[11,28,47,74],yaw=74,roll=True,elev=9)
 take('checks/learn-0000.npz',[101],yaw=28,roll=True,elev=13.)
 Path('checks/camera-pilot.json').write_text(json.dumps(dict(shots=items),indent=1)+'\n')
 print('PILOT',len(items),'frames')
if __name__=='__main__':pilot()
