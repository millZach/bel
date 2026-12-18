"""Reveal the actual spike counts and the three recorded right-leg setpoints."""
import sys,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'render'))
from cortex import Cortex
from lettering import *
class Flight:
 def __init__(self,clip=None,graph=None):
  self.data=clip
  self.net=graph
  self.map=Cortex(1020,504,circuit=graph)
  if clip is None:return
  assert np.array_equal(clip['root'],graph['root'])
  ticks=self.ticks=int(clip['ticks'])
  self.sz=graph['sizes'];self.ab=np.cumsum(self.sz)
  # Two sensor views of a single policy are combined for the 21 motor outputs.
  self.spikes=clip['spikes'];self.mu=self.spikes.mean(1).astype('f')
  self.targets=np.degrees(clip['desired'][:,[3,6,7]])
  self.contacts=clip['state'][:,[4,9],13]
  self.torque=clip['state'][:,[2,3,4],16]
 def brightness(self,i,detail=None):
  if detail is not None:
   from nerve import spike_times
   # Zoom in on the direct (unreflected) pass. Compute the exact crossing
   # schedule. This timing expansion doesn't interpolate any robot pose.
   assert 0<=detail<self.ticks*3
   phase=detail//self.ticks;tick=detail%self.ticks
   ev=spike_times(self.data['drive'][i,0],self.net['phase'],self.ticks)
   assert np.array_equal(ev.sum(0),self.spikes[i,0])
   activity=ev[tick].astype('f')+.24*ev[tick-1]*(tick>0)
   return np.where(self.map.layers_id==phase,activity,0.),phase
  base=self.mu[i]/self.ticks
  prev=self.mu[max(i-1,1)]/self.ticks
  # Brightness is a nonlinear exposure of actual model counts. A rise has
  # extra contrast because many neurons have similar tonic firing rates.
  level=base**2.2*.68+3.4*np.maximum(0,base-prev)
  return level,None
 def plot(self,i,yaw=3.,pitch=6.,zoom=1.,close=0.,detail=None):
  level,phase=self.brightness(i,detail)
  return self.map.frame(yaw,pitch,level,zoom=zoom,center=close,phase=phase,light=.60-.24*close)
 def display(self,i=0,start=0,mode='normal',yaw=0.,pitch=5.,zoom=1.,close=0.,detail=None):
  im=Image.new('RGB',(1104,1080),INK);d=ImageDraw.Draw(im)
  if mode=='anatomy':
   caps(d,(61,72),'FIRST LIGHT   /   FLYWIRE',18,TEAL,2)
   write(d,(59,151),'The fruit fly brain',63,BONE,575)
   p=self.map.anatomy(yaw,pitch,zoom,names=(i>35))
   im.paste(Image.fromarray(p),(41,178))
   write(d,(61,727),'139,241 mapped neuron locations',33,BONE,560)
   bar(d,(61,768,978),(52,63,71))
   if i>35:
    disc(d,(71,836),7,TEAL);write(d,(94,845),'Ascending neurons',29,BONE)
    disc(d,(71,912),7,GOLD);write(d,(94,921),'Descending neurons',29,BONE)
    write(d,(1039,845),'Inputs to the brain',24,MIST,470,False,'rs')
    write(d,(1039,921),'Outputs to the body',24,MIST,470,False,'rs')
   else:
    write(d,(61,842),'Each point marks a cell in the published fly map.',30,MIST)
   write(d,(61,1015),'FlyWire Consortium   /   FAFB v783',20,MIST,450,True)
   return im
  p=self.plot(i,yaw,pitch,zoom,close,detail)
  im.paste(Image.fromarray(p),(41,151))
  caps(d,(60,63),'FIRST LIGHT   /   FLYWIRE',17,TEAL,1.8)
  title='One motor decision' if detail is not None else {'start':'Before training','slide':'Sliding forward','early':'First steps'}.get(mode,'Inside a step')
  write(d,(58,133),title,56,BONE,580)
  if detail is None:write(d,(1037,127),'512 cells  /  30 Hz',22,MIST,500,True,'rs')
  else:write(d,(1037,127),'Time expanded',22,MIST,500,True,'rs')
  phase=detail//self.ticks if detail is not None else None
  for j,(label,cx,color) in enumerate([('Inputs',75,TEAL),('Relays',412,BLUE),('Outputs',757,GOLD)]):
   show=phase is None or j==phase
   disc(d,(cx,677),7,color if show else (62,72,84))
   write(d,(cx+24,686),label,27,BONE if show else MIST,550)
   write(d,(cx+155,685),f'{self.sz[j]:3d}',21,color if show else MIST,550,True)
  bar(d,(61,727,976),(49,59,69))
  if detail is not None:
   caps(d,(62,793),'MODEL SPIKES    /    DIRECT PASS',17,MIST)
   from nerve import spike_times
   k=detail%self.ticks;j=phase
   ev=spike_times(self.data['drive'][i,0],self.net['phase'],self.ticks)
   first=0 if phase==0 else self.ab[phase-1];b=self.ab[phase]
   selected=ev[:,first:b];color=[TEAL,BLUE,GOLD][j]
   labels=['Incoming signals','Central circuit','Motor readout']
   write(d,(60,868),labels[j],44,BONE,560)
   write(d,(1035,866),f'{int(selected[k].sum()):3d} spikes',35,color,560,True,'rs')
   w=940//self.ticks
   for a in range(self.ticks):
    xx=64+a*(965//self.ticks);floor=995
    h=(selected[a].mean()*.86+.14)*124
    d.rounded_rectangle((xx,floor-h,xx+w-8,floor),3,fill=color if a==k else ((78,91,105)if a<k else (33,39,48)))
   return im
  caps(d,(61,785),'RIGHT LEG',18,BONE,1.65)
  write(d,(1036,784),'Motor targets in degrees',20,MIST,450,False,'rs')
  names=['Hip','Knee','Ankle'];colors=[TEAL,BONE,GOLD]
  # Equal spacing along time. Range per joint is fixed across all takes.
  for j,label in enumerate(names):
   yy=847+j*72
   write(d,(62,yy),label,26,BONE,510);write(d,(1037,yy),f'{self.targets[i,j]:+.1f}°',23,colors[j],500,True,'rs')
   r,s=159,878;length=66
   bar(d,(r,yy-9,s-r),(42,53,64))
   a=max(0,i-length);span=self.targets[a:i+1,j];width=(s-r)*(len(span)-1)/length
   limits=[(-38,20),(-4,56),(-32,12)][j]
   end=chart(d,s-width,yy-35,width,52,span,limits,colors[j],3)
   if end:disc(d,end,4,colors[j])
  return im
if __name__=='__main__':
 f=Flight();f.display(76,mode='anatomy',yaw=-12.,pitch=7.).resize((736,720),Image.Resampling.LANCZOS).save('checks/map-guide.png')
