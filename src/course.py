"""Robot-centric command interface. Rotate measured vectors into the requested
heading. Nothing in this module rotates the physical bodies or edits their path."""
import numpy as np
from env import *
X_IDX=np.array([4,7,9,12,15,18,21,23,91,96,99,101,106,109,114,117,119,124],int)
def heading(z):
 q=z[:,0,3:7];w,x,y,u=q.T
 return np.arctan2(2.*(x*y+w*u),1.-2.*(x*x+u*u))
def wrap(a):return np.arctan2(np.sin(a),np.cos(a))
def rotate(x,y,angle):
 c=np.cos(angle);s=np.sin(angle)
 return x*c+y*s,y*c-x*s
def cadence(speed):return (.68+.31*speed)*np.clip(speed*4,0,1)
def scan(z,target,speed,phase,angle,turn_rate=None,anticipate=None,heights=None):
 n=len(z)
 o,r=sense(z,target,speed,phase)
 h=angle[None,:]
 # Undo sensor gains for the two axes with different normalizations.
 o[:,24]*=2.;o[:,[92,110]]*=4./3.
 x,y=rotate(o[:,X_IDX].T,o[:,X_IDX+1].T,h)
 o[:,X_IDX]=x.T;o[:,X_IDX+1]=y.T
 o[:,24]*=.5;o[:,[92,110]]*=.75
 ramp=np.clip(speed/.38,0.,1.)
 o[:,1:3]*=ramp[:,None]
 if turn_rate is not None:o[:,23]+=.60*turn_rate
 if anticipate is not None:o[:,127]=anticipate
 if heights is not None:
  # Measured ground height under the pelvis, then under each boot. Optional
  # look-ahead heights are measured relative to the support plane.
  o[:,3]-=heights[:,0]*3.;o[:,27]-=heights[:,0]
  for i,q in enumerate((91,109)):
   o[:,q+2:q+4]=np.minimum(3.,(z[:,4+5*i,14:16]-heights[:,i+1,None])*12.)
   r[:,10+i]-=heights[:,i+1]
  if heights.shape[1]>3:
   o[:,127]=np.clip((heights[:,3]-heights[:,0])*12.,-1.5,1.5)
   o[:,27]+=np.clip((heights[:,4]-heights[:,0])*6.,-1.,1.)
 return np.clip(o,-5.,5.),r
def oriented(z,r,angle,height=None):
 # Only the reward sees this copy. The solver and the camera use world coordinates.
 q=z.copy();v=r.copy()
 v[:,3],v[:,4]=rotate(r[:,3],r[:,4],angle)
 q[:,:,0],q[:,:,1]=rotate(z[:,:,0],z[:,:,1],angle[:,None])
 q[:,:,0]-=q[:,0:1,0].copy();q[:,:,1]-=q[:,0:1,1].copy()
 if height is not None:q[:,:,2]-=height[:,None]
 return q,v
def nav_reward(z,o,r,last,change,level):
 raw,done=reward_walk(z,o,r,last,change,level)
 speed=o[:,0];halt=np.clip(1.-speed/.32,0.,1.)
 user=np.exp(-6.5*(speed+r[:,4])**2-6*r[:,3]**2)
 head=np.exp(-11.*(2.+o[:,8]+o[:,22]))
 square=np.mean(o[:,49:70]**2,axis=1)
 still=(z[:,4,13]+z[:,9,13])*.5
 pose=np.exp(-20.*(1.-o[:,6])-17.*(1.-o[:,11])-.4*np.mean(o[:,28:49]**2,1))
 balance=np.exp(-11.*np.sum(r[:,3:6]**2,1)-.66*square)
 earned=(1.02*user+.41*head+.34*pose+.36*still+1.62*balance+.27*np.exp(-5*square))
 cost=.12*np.square(change/SCALE).mean(1)+.02*r[:,7]+.09*np.sum(r[:,8:10]**2,1)
 hold=.1*(earned-np.minimum(cost,2.1))-done*.75
 score=(1.-halt)*(raw+.035*head+.038*user)+halt*hold
 return score.astype('f'),done
def profile(count,n,kind='demo'):
 # Goals only. All limb movements are issued by the controller.
 t=np.arange(count,dtype='f')[:,None]/30.
 side=np.where(np.arange(n)%2,-1.,1.)[None,:].astype('f')
 def slope(left,right):return np.clip((t-left)/(right-left),0.,1.)
 def arc(left,right):
  u=slope(left,right);return u*u*(3-2*u)
 s=.57+.26*slope(1.85,2.42)-.83*slope(5.55,6.26)+.67*slope(8.55,9.26)-.23*slope(12.82,13.56)
 h=side*(arc(1.35,4.65)*1.17-arc(9.3,12.95)*1.33)
 if kind=='demo':
  h=side*(arc(1.35,5.38)*1.571-arc(9.3,13.91)*1.83)
 elif kind=='straight':
  h[:]=0.
 elif kind=='turn':
  h=side*arc(1.3,7.7)*np.pi
  s[:]=.64
 elif kind=='stop':h[:]=0.;s=.64*(1.-slope(3.,3.5)+slope(6.,6.54))
 v=np.broadcast_to(s,(count,n)).copy()
 a=np.broadcast_to(h,(count,n)).copy()
 return np.maximum(v,0.).astype('f'),a.astype('f')
def evaluate(policy,c,speeds,headings,phase,threads=4,neural=False,servo=command,scan_fn=scan,cadence_fn=cadence,
             external=None,heights_fn=None,terrain=None,theta=0,iterations=16,corrections=5):
 # Record the outcome after every 30 Hz decision. One placement. If a robot
 # falls it remains in the world, so a reset cannot improve the test.
 n=len(c);T=len(speeds)
 actor=policy
 if isinstance(policy,(str,Path)):
  from learning import load
  actor=load(policy)
 assert speeds.shape==headings.shape==(T,n)
 if neural:actor.retain=True
 target=rest(n);ph=phase.copy();store={}
 def capture(j,**d):
  for k,x in d.items():
   if k not in store:store[k]=np.empty((n,T+1,*x.shape[1:]),x.dtype)
   store[k][:,j]=x
 yaw=np.diff(headings,axis=0,prepend=headings[0:1])*30.
 acc=np.diff(speeds,axis=0,prepend=speeds[0:1])*30.
 push=np.zeros((n,3),'f')
 with Batch(n,threads=threads,iterations=iterations,corrections=corrections)as b:
  if terrain is not None:b.terrain(terrain)
  z=b.reset(c,target)
  o,r=sense(z,target,speeds[0],ph)
  capture(0,state=z,desired=target,clock=ph,info=r,raw=target*0.,mode=np.zeros(n,'i'),impulse=push,
          pace=speeds[0],bearing=headings[0],turn=yaw[0])
  if neural:
   blank=np.zeros((n,2,len(actor.ids)),'uint8')
   capture(0,spikes=blank,drive=blank.astype('f'),readings=o)
  for t in range(T):
   v=speeds[t];h=headings[t]
   g=heights_fn(z,h) if heights_fn is not None else None
   obs,_=scan_fn(z,target,v,ph,h,yaw[t],acc[t],g)
   a=actor.call(obs)
   target=servo(target,a)
   if neural:capture(t+1,spikes=actor.counts,drive=actor.drive,readings=obs)
   kick=external.get(t,push) if external is not None else push
   z=b.advance(target,kick)
   ph+=np.float32(2*np.pi/30.)*cadence_fn(v)
   o,r=sense(z,target,v,ph)
   capture(t+1,state=z,desired=target,clock=ph,info=r,raw=a,mode=np.zeros(n,'i'),impulse=kick,pace=v,bearing=h,turn=yaw[t])
  store.update(geometry=np.array([HULL]*n),config=c.copy(),phase0=phase,speed=speeds.mean(0),settings=np.tile([30,120,iterations,corrections],(n,1)))
  if terrain is not None:store['terrain']=terrain.copy()
  if neural:
   store.update(root=np.tile(actor.ids,(n,1)),ticks=np.full(n,actor.ticks),topology=np.array([actor.topology]*n))
 return store
