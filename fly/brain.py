"""Orthographic views of actual FlyWire anchor coordinates and logged network events.
Positions are in micrometres. Curves connect observed partners and are drawn for
clarity only. They do not purport to trace the branch morphology of a neurite.
"""
from pathlib import Path
import numpy as np, math
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def glow(a,r):return gaussian_filter(a,r,mode='constant',truncate=3.)
def resize(a,size,how):return np.asarray(Image.fromarray(a).resize(size,how))
def normalize(a,b=1.):return np.clip(a*float(b),0.,1.)
class Map:
 def __init__(self,w=1030,h=566,circuit=None):
  self.w=w;self.h=h
  src=dict(np.load(root/'anatomy.npz'))
  self.ids=src['ids'];self.valid=src['visible']
  raw=src['point'].copy()
  self.pos=(np.nan_to_num(raw,nan=0.)-np.array([503.,254.,144.],'f'))*np.array([-1.,-1.,1.],'f')
  self.layers=src['kind']
  rng=np.random.default_rng(2108)
  self.shade=rng.uniform(.41,1.06,len(self.ids)).astype('f')
  self.shade[~self.valid]=0.
  # Give the more diffuse central brain and the dense lobes comparable opacity.
  self.shade[self.layers=='optic']*=.73
  self.shade[np.isin(self.layers,['ascending','descending','sensory_ascending'])]*=1.46
  self.data=circuit;self.projected=None
  y,x=np.ogrid[-1:1:complex(h),-1:1:complex(w)]
  self.halo=np.exp(-1.92*(x*x+y*y)).astype('f')
  self.lut=(np.clip(255.*(1.-np.exp(-np.linspace(0,5,2048))),0.,255.)+.5).astype('uint8')
  self.color=np.array([.72,.849,.945],'f')
  self.order=None
 def view(self,yaw=0.,pitch=0.,zoom=1.,pan=(0.,0.)):
  a,b=np.deg2rad((yaw,pitch))
  cy,sy,cp,sp=math.cos(a),math.sin(a),math.cos(b),math.sin(b)
  mat=np.array([[cy,0,-sy],[sy*sp,cp,cy*sp],[sy*cp,-sp,cp*cy]],'f')
  cam=self.pos@mat.T
  scale=min(self.w/926.,self.h/496.)*zoom
  cam[:,0]=cam[:,0]*scale+self.w*(.5+pan[0])
  cam[:,1]=self.h*(.5+pan[1])-cam[:,1]*scale
  self.projected=cam
  return cam
 def density(self,mask=None,gain=1.):
  if self.projected is None:self.view(-10,8)
  w,h=self.w,self.h
  p=self.projected
  inside=(p[:,0]>1)&(p[:,0]<w-2)&(p[:,1]>1)&(p[:,1]<h-2)&self.valid
  if mask is not None:inside&=mask
  x,y,z=p[inside].T
  ix=x.astype('i');iy=y.astype('i');fx=x-ix;fy=y-iy
  energy=self.shade[inside]*(1.+.00415*z)
  energy=np.clip(energy,.17,2.35)*gain
  base=iy*w+ix
  canvas=np.zeros(w*h,'f')
  for label,weight in [(base,(1.-fx)*(1.-fy)),(base+1,fx*(1.-fy)),(base+w,(1.-fx)*fy),(base+w+1,fx*fy)]:
   canvas+=np.bincount(label,weight*energy,minlength=w*h).astype('f')
  return canvas.reshape(h,w)
 def still(self,yaw=-11,pitch=8,zoom=1.):
  self.view(yaw,pitch,zoom)
  d=self.density()
  body=glow(d,.45)+.3*glow(d,1.55)+.16*glow(d,3.2)
  haze=glow(resize(d,(self.w//5,self.h//5),Image.Resampling.BOX),4.)
  haze=resize(haze,(self.w,self.h),Image.Resampling.BILINEAR)
  # Gentle roll-off in the optic lobes. Individual anchor points remain visible.
  a=(.80*body/(1.35+haze*2.5)+.091*haze+.024*self.halo)
  im=a[:,:,None]*self.color+np.array([.024,.030,.039],'f')
  return im
 def display(self,im):
  return self.lut[np.minimum(2047,np.maximum(0,(im*409.4).astype('i')))]
def preview():
 m=Map();img=m.display(m.still());Image.fromarray(img).save('checks/brain-site.png')
if __name__=='__main__':preview()
