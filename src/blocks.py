"""Four-point initial placement for the track experiment.
Solve the two-link legs once for a staggered stance. The ground, hands
and boots are physical contacts. The solver has full authority after reset.
SI units. Pitch is positive forward. Global -Y points down the track.
"""
from math import sin,cos,atan2,acos,hypot
import numpy as np
from body import config,rest,LO,HI

def stance(n=1,front=0,tilt=1.12,chest=1.86,arm=-.14,elbow=-.18,width=.115,lead=.15,trail=.685,front_foot=.53,back_foot=.89):
 # The distal forearm collision volume ends with a round knuckle support.
 # Compute the height of that support from the axes used by the simulator.
 q=rest(n);q[:,:3]=[chest-tilt,0.,0.]
 def down(rel):
  return cos(chest)*cos(rel)*cos(width)-sin(chest)*sin(rel)
 local=arm-chest
 pelvis=.2627*down(local)+.3755*down(local+elbow)+.066-.145*cos(tilt)-.25275*cos(chest)
 for j,hand in ((3,-1),(12,1)):
  first=(front==0)==(j==3)
  y,p=(lead,front_foot) if first else (trail,back_foot)
  ankle=.017+.238*sin(p)+.1754*cos(p)
  d=pelvis-ankle;u=.4181;v=.4736
  k=acos((d*d+y*y-u*u-v*v)/(2.*u*v))
  alpha=atan2(y,d)-atan2(v*sin(k),u+v*cos(k))
  q[:,j:j+9]=[alpha-tilt,0.,0.,k,p-alpha-k,0.,local,hand*width,elbow]
 if not ((q>=LO)&(q<=HI)).all():raise ValueError(('stance outside the joint limits',np.nonzero((q<LO)|(q>HI))[1],np.round(q[0],3)))
 c=config(n,pitch=tilt,height=pelvis+.00045)
 return c,q

def hold(c,q,frames=30,iterations=64,corrections=12,threads=1):
 from body import Batch
 with Batch(len(q),threads=threads,iterations=iterations,corrections=corrections)as b:
  x=[b.reset(c,q).copy()]
  for i in range(frames):x.append(b.advance(q).copy())
 return np.stack(x,1)
