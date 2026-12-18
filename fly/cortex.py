"""Anatomical point cloud, fixed edge geometry and event-driven illumination."""
from brain import Map,glow,root,np,Image,ImageDraw,math
from pathlib import Path
from scipy.ndimage import gaussian_filter
import time
MINT=np.array([.066,.879,.817],'f')
RELAY=np.array([.459,.667,1.],'f')
GOLD=np.array([1.,.46,.137],'f')
def blur(a,r):
 return gaussian_filter(a,(r,r,0),mode='constant',truncate=2.85)
def colored(img,i,j,rgb):
 for k in range(3):
  np.add.at(img[:,:,k],(i,j),rgb[:,k])
def add_ink(shape,xy,intensity):
 # Fractional pixel coverage at the exact projected point.
 h,w=shape
 i=xy[:,0].astype('i');j=xy[:,1].astype('i')
 fx=xy[:,0]-i;fy=xy[:,1]-j
 v=(i>=0)&(j>=0)&(i+1<w)&(j+1<h)
 a=np.zeros((h,w,3),'f')
 for u,t,c in ((0,0,(1-fx)*(1-fy)),(0,1,(1-fx)*fy),(1,0,fx*(1-fy)),(1,1,fx*fy)):
  colored(a,j[v]+t,i[v]+u,intensity[v]*c[v,None])
 return a
def smaller(img,w,h):
 return np.stack([np.asarray(Image.fromarray(img[:,:,c]).resize((w,h),Image.Resampling.BILINEAR))for c in range(3)],axis=2)
class Cortex(Map):
 def __init__(self,w=1014,h=488,circuit=None):
  super().__init__(w,h,circuit)
  if circuit is None:return
  c=circuit
  self.groups=c['sizes'].tolist();self.idx=c['index'];self.k=len(self.idx)
  assert (self.ids[self.idx]==c['root']).all()
  n,m,l=self.groups
  self.layers_id=np.repeat(np.arange(3),self.groups)
  self.cmap=np.stack((MINT,RELAY,GOLD))[self.layers_id]
  links=[];power=[]
  for label,left,right in [('a',0,n),('b',n,n+m)]:
   grid=c['contacts_'+label];x,y=np.nonzero(grid)
   links.append(np.stack((x+left,y+right),1))
   imp=np.sqrt(grid[x,y])
   power.append(np.clip(imp/np.percentile(imp,91),.24,1.))
  self.links=np.vstack(links);self.edges=np.hstack(power).astype('f')
 def background(self,yaw,pitch,zoom=1.,center=0.,light=.86):
  self.view(yaw,pitch,1.)
  p=self.projected
  # Fit the selected cells in the central field when moving closer.
  if center and self.data is not None:
   a=p[self.idx,:2];mid=np.median(a,0)
   shift=(mid-np.array([self.w/2,self.h/2]))*center
  else:shift=0.
  p[:,:2]=(p[:,:2]-np.array([self.w/2,self.h/2])-shift)*zoom+np.array([self.w/2,self.h/2])
  d=self.density(gain=min(zoom,1.48))
  haze=glow(np.asarray(Image.fromarray(d).resize((self.w//5,self.h//5),Image.Resampling.BOX)),3.2)
  haze=np.asarray(Image.fromarray(haze).resize((self.w,self.h),Image.Resampling.BILINEAR))
  foreground=glow(d,.44)+.24*glow(d,1.4)
  density=light*(.82*foreground/(1.45+2.6*haze)+.044*haze+.017*self.halo)
  return density[:,:,None]*self.color
 def anatomy(self,yaw,pitch,zoom=1.,names=None):
  base=self.background(yaw,pitch,zoom,0.,.98 if not names else .54)
  if names:
   for col,cats in ((MINT,['ascending','sensory_ascending']),(GOLD,['descending'])):
    m=np.isin(self.layers,cats)
    d=self.density(m,1.2)
    base+=(1.04*glow(d,.62)+.64*glow(d,2.1))[:,:,None]*col
  return self.tone(base)
 def tone(self,im):
  edges=np.minimum(1.,np.minimum(np.arange(self.h)+1,self.h-np.arange(self.h))/36.).astype('f')
  sides=np.minimum(1.,np.minimum(np.arange(self.w)+1,self.w-np.arange(self.w))/38.).astype('f')
  im*=edges[:,None,None]*sides[None,:,None]
  return self.display(im+np.array([.033,.042,.055],'f'))
 def frame(self,yaw,pitch,levels,zoom=1.,center=0.,phase=None,light=.64):
  base=self.background(yaw,pitch,zoom,center,light)
  p=self.projected[self.idx,:2];level=np.asarray(levels,'f')
  assert level.shape==(self.k,)
  tail,head=self.links.T
  e=self.edges*np.clip(level[tail],0.,1.45)
  if phase is not None:
   e*=self.layers_id[tail]==phase
  # These are graphic connectors between measured partners, not traced axons.
  order=np.argsort(-e,kind='stable')[:260]
  u,v=tail[order],head[order];src,dst=p[u],p[v]
  t=np.linspace(0.,1.,196,dtype='f')[None,:,None]
  ab=dst-src
  norm=np.maximum(1.,np.linalg.norm(ab,axis=1))
  perp=(np.stack((-ab[:,1],ab[:,0]),1)/norm[:,None])*np.minimum(12.,norm*.085)[:,None]
  points=src[:,None,:]+ab[:,None,:]*t+4.*t*(1-t)*perp[:,None,:]
  color=self.cmap[u,None,:]*(1.-t)+self.cmap[v,None,:]*t
  emission=color*e[order,None,None]*np.minimum(norm[:,None,None]/196.,1.45)*.41
  links=add_ink((self.h,self.w),points.reshape(-1,2),emission.reshape(-1,3))
  energ=self.cmap*level[:,None]
  nodes=add_ink((self.h,self.w),p,energ)
  sharp=blur(nodes,.76);soft=blur(nodes,1.96)
  broad=smaller(blur(smaller(nodes,self.w//4,self.h//4),1.74),self.w,self.h)
  geo=blur(links,.68)
  return self.tone(base+14.*sharp+27.*soft+64.*broad+geo)
def still(dest,highlight=False):
 m=Cortex();base=m.anatomy(16.,7.,names=highlight)
 Image.fromarray(base).save(dest)
if __name__=='__main__':
 still('checks/brain-classes.png',True)
