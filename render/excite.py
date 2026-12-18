"""A schematic of actual activation magnitudes and strong weighted contributions.
Layers are arranged for legibility. Their positions have no biological meaning.
"""
import math,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
from learning import load,turn
from lettering import *
LILAC=(180,166,255)
PALETTE=np.array([[.11,.93,.845],[.32,.66,1.],[.68,.5,1.],[1.,.50,.106]],'f')
def blur(im,r):
 return gaussian_filter(im,(r,r,0),mode='constant',truncate=2.65)
def add(h,w,pix,power):
 u,v=pix.T;x,y=np.floor(u).astype(int),np.floor(v).astype(int)
 I=(x>=0)&(y>=0)&(x<w-1)&(y<h-1)
 x=x[I];y=y[I];a=u[I]-x;b=v[I]-y
 z=np.zeros((h,w,3),'f')
 for p,q,f in [(0,0,(1.-a)*(1.-b)),(1,0,a*(1.-b)),(0,1,(1.-a)*b),(1,1,a*b)]:
  col=power[I]*f[:,None]
  for c in range(3):np.add.at(z[:,:,c],(y+q,x+p),col[:,c])
 return z
def clouds(n,k):
 # A sunflower layout spreads each real layer across a shallow curved disk.
 j=np.arange(n,dtype='f');t=(j+.5)/n
 r=np.sqrt(t)
 theta=(math.pi*(3.-math.sqrt(5.)))*j+.91*k
 xx=np.cos(theta)*r;yy=np.sin(theta)*r
 return np.stack((xx,yy,np.sin(j*.63+k*.79)*.38+.62*(r-.4)),1)
class Dense:
 def __init__(self,trace='takes/brain-baseline.npz',*,signals=None):
  f=dict(np.load(trace)) if signals is None else signals
  self.src=str(f['source']);self.data=dict(np.load(self.src))
  self.net=load(str(f['policy']));self.layers=[f['layer'+str(j)]for j in range(4)]
  self.combined=f['combined'];self.setpoints=np.degrees(f['desired'][:,[3,6,7]])
  self.sizes=self.net.dims;self.banks=[clouds(n,i)for i,n in enumerate(self.sizes)]
  self.mats=self.net.p[::2];self.n=len(self.combined)
  self.weighted=[np.sqrt(np.mean(x*x,axis=1))for x in self.layers]
  self.weighted[-1]=abs(self.combined)
  self.weights=[np.abs(w) for w in self.mats]
  self.scales=[.83,.75,.95,1.25]
  self.diff=[np.sqrt(np.mean(np.diff(x,axis=0,prepend=x[:1])**2,axis=1))for x in self.layers]
  self.diff[-1]=np.abs(np.diff(self.combined,axis=0,prepend=self.combined[:1]))
  self.norms=[.50,.50,.53,.54]
  self.w=1010;self.h=505
  y,x=np.mgrid[0:self.h,0:self.w]
  self.bg=np.zeros((self.h,self.w,3),'f')
  for i,c in enumerate((108,359,628,902)):
   self.bg+=np.exp(-np.square((x-c)/161.)-np.square((y-250)/184.))[:,:,None]*PALETTE[i]*.033
  self.lut=np.round(255.*(1.-np.exp(-np.linspace(0.,6.5,4096)))).astype('uint8')
 def layout(self,t=0.):
  places=[]
  for i,sheet in enumerate(self.banks):
   x,y,z=sheet.T
   a=.29*np.sin(t*1.45+.38*i-.84)
   scale=1.+z*.097
   tilt=np.sin(.72*t-.7)*.078
   cy,cx=249,(108,359,628,902)[i]
   dx=89*(np.cos(a)*x+np.sin(a)*z)
   dy=(191,213,207,165)[i]*y
   u=cx+(dx+tilt*dy)*scale;v=cy+(dy-tilt*dx)*scale+z*19
   places.append(np.stack((u,v),1).astype('f'))
  return places
 def network(self,i,move=0.,detail=None):
  pos=self.layout(move);levels=[];highlights=[];freq=[]
  for j in range(4):
   a=np.clip(self.weighted[j][i]/self.scales[j],0.,1.65)
   velocity=np.clip(self.diff[j][i]/self.norms[j],0.,1.3)
   show=1. if detail is None or detail==j else .20
   e=(.085+.97*np.power(a,1.6)+.91*velocity)*show
   levels.append(e)
   highlights.append(PALETTE[j]*e[:,None])
   freq.append(velocity)
  rays=[];energy=[]
  for j in range(3):
   mag=self.weighted[j][i][:,None]*self.weights[j]
   # The readout combines direct and reflected passes. Re-index the second
   # set of motor contributions in the same order as the plotted limbs.
   if j==2:
    u=self.layers[2][i];w=self.mats[2]
    mag=abs(.5*(u[0,:,None]*w+turn(u[1,:,None]*w)))
   # Draw a small changing subset of the largest actual contributions.
   k=172 if j<2 else 126
   idx=np.argpartition(mag.ravel(),-k)[-k:]
   a,b=np.unravel_index(idx,mag.shape)
   e=np.clip(mag[a,b]/[.32,.34,.24][j],0,2.)
   show=1. if detail is None or detail in (j,j+1) else .075
   if detail==3 and j==2:
    show=np.where(b==6,3.9,.13)
   t=np.linspace(0,1,223,dtype='f')[None,:,None];s=1.-t
   left=pos[j][a,None];right=pos[j+1][b,None]
   shape=t*t*(3.-2.*t)
   p=s*left+t*right
   p[:,:,1]=(left*(1.-shape)+right*shape)[:,:,1]
   power=(.28+.66*np.clip(freq[j][a],0.,1.))*e*show
   lens=np.maximum(1.,np.linalg.norm(right-left,axis=2)/223.)
   k0=(s*PALETTE[j]+t*PALETTE[j+1])*power[:,None,None]*lens[:,:,None]
   rays.append(p.reshape(-1,2));energy.append(k0.reshape(-1,3))
  g=add(self.h,self.w,np.vstack(rays),np.vstack(energy))
  n=add(self.h,self.w,np.vstack(pos),np.vstack(highlights))
  image=self.bg+.54*blur(g,.79)+.16*blur(g,2.95)
  image+=29.*blur(n,.88)+43.*blur(n,2.17)+58.*blur(n,5.8)
  if detail==3:
   m=add(self.h,self.w,pos[3][6:7],PALETTE[3:4])
   image+=164.*blur(m,4.5)
  image+=np.array([.033,.041,.057],'f')
  return Image.fromarray(self.lut[np.clip(np.rint(image*(4095/6.5)),0,4095).astype('i')])
 def display(self,k,move=0.,detail=None,title=None):
  assert 0<=k<self.n
  im=Image.new('RGB',(1104,1080),INK);d=ImageDraw.Draw(im)
  caps(d,(61,64),'FIRST LIGHT   /   NEURAL NETWORK',17,TEAL,1.8)
  write(d,(58,136),title or ('Inside a step' if detail is None else 'One motor decision'),56,BONE,575)
  write(d,(1036,127),'30 Hz' if detail is None else 'Time expanded',22,MIST,500,True,'rs')
  im.paste(self.network(k,move,detail),(47,144))
  for j,(label,xx,col)in enumerate([('Inputs',63,TEAL),('Hidden 1',316,BLUE),('Hidden 2',584,LILAC),('Motors',862,GOLD)]):
   show=detail is None or j==detail
   disc(d,(xx+6,671),6,col if show else (52,68,77));write(d,(xx+24,680),label,25,BONE if show else MIST,530)
   write(d,(xx+[111,139,139,118][j],679),str(self.sizes[j]),22,col if show else MIST,530,True)
  bar(d,(61,722,974),(46,57,66))
  if detail is not None:
   caps(d,(62,790),'SIGNAL STRENGTH',17,MIST,1.55)
   label=['Balance, motion and contact','First hidden layer','Second hidden layer','Right knee command'][detail]
   write(d,(60,856),label,40,BONE,565)
   points=self.weighted[detail][k];n=len(points);tone=[TEAL,BLUE,LILAC,GOLD][detail]
   if detail==3:write(d,(1035,856),f'{self.setpoints[k,1]:+.1f}°',35,GOLD,550,True,'rs')
   for j,v in enumerate(points):
    dx=975./n;xx=61.+j*dx
    b=992;h=min(1.,float(v)/self.scales[detail])*93
    d.rectangle((round(xx),b-max(1,round(h)),round(xx+dx*.72),b),fill=tone if detail!=3 or j==6 else (104,84,69))
   write(d,(61,1033),'Length shows magnitude. The two sensor views share one set of weights.',18,MIST)
  else:
   caps(d,(61,781),'RIGHT LEG',18,BONE,1.65)
   write(d,(1036,781),'Motor targets in degrees',21,MIST,460,False,'rs')
   for j,(name,color)in enumerate([('Hip',TEAL),('Knee',BONE),('Ankle',GOLD)]):
    y=847+72*j
    write(d,(62,y),name,26,BONE,510)
    write(d,(1037,y),f'{self.setpoints[k,j]:+.1f}°',23,color,500,True,'rs')
    x,t=159,875;num=66;bar(d,(x,y-9,t-x),(43,52,65))
    values=self.setpoints[max(0,k-num):k+1,j];w=(t-x)*(len(values)-1)/num
    r=[(-49,15),(-6,61),(-34,12)][j]
    end=chart(d,t-w,y-35,w,52,values,r,color,3)
    if end:disc(d,end,4,color)
  return im
if __name__=='__main__':
 import time
 net=Dense()
 t=time.monotonic()
 for i,d in enumerate([None,0,1,2,3]):
  im=net.display(64,move=.35,detail=d)
  im.resize((575,563),Image.Resampling.LANCZOS).save(f'checks/net-{i}.png')
 print('average',round((time.monotonic()-t)/5,3))
