"""Continuous walk, sprint, brake and restart. A demand changes speed only.
Two independently trained actors share the measured state and oscillator.
No reset or dynamic-body override between controllers.
"""
from course import Batch,HULL,rest,cadence,sense,scan,command,MASS
from learning import load
import relay,rollout
import numpy as np

def route(top=5.18,acc=1.42,brake=1.12,hold=3.,slow=.64):
 a=2.4;b=a+(top-slow)/acc;c=b+hold;d=c+(top-slow)/brake
 e=d+1.30;f=e+.76;g=f+2.65;h=g+.66;z=h+2.5
 ix=[0.,a,b,c,d,e,f,g,h,z]
 times=np.arange(round(z*30))/30.
 return np.interp(times,ix,[slow,slow,top,top,slow,slow,0.,0.,slow,slow]).astype('f'),np.array(ix)
def guide(z,g):
 vx=(z[:,:,7]*MASS).sum(1)/MASS.sum()
 return np.clip(-g*(z[:,0,0]+.32*vx),-.138,.138).astype('f')
def split(speed,lo,hi):
 assert hi>lo
 x=np.clip((speed-lo)/(hi-lo),0.,1.)
 return np.float32(x*x*(3.-2*x))
def execute(walker,runner,z,target,ph,v,h,beta):
 # The same scalar mix is used for all 21 setpoints. It depends only on the speed demand.
 w=walker.call(scan(z,target,v,ph,h)[0])
 r=runner.call(relay.observe(z,target,v,ph,h)[0])
 aw=command(target,w)
 ar=relay.servo(target,r)
 nxt=aw*(np.float32(1)-beta)+ar*beta
 hz=cadence(v)*(np.float32(1)-beta)+relay.freq(v)*beta
 return nxt,w,r,hz
def sample(walk,run,c,phase,demand,lo=.73,hi=1.10,gain=.18,iterations=224,corrections=22,threads=2):
 assert HULL=='outer'
 a=load(walk);b=load(run);n=len(c);t=len(demand)
 target=rest(n);store={};ph=phase.copy()
 null=np.zeros((n,3),'f')
 def snapshot(j,z,v,h,w,r,beta):
  for k,x in dict(state=z,desired=target,clock=ph,pace=v,bearing=h,raw_walk=w,raw_run=r,
    info=sense(z,target,v,ph)[1],blend=np.full(n,beta,'f'),mode=np.zeros(n,'i'),impulse=null).items():
   if k not in store:store[k]=np.empty((n,t+1,*x.shape[1:]),x.dtype)
   store[k][:,j]=x
 with Batch(n,threads=threads,iterations=iterations,corrections=corrections) as world:
  z=world.reset(c,target)
  snapshot(0,z,np.full(n,demand[0],'f'),np.zeros(n,'f'),target*0.,target*0.,0.)
  for i,speed in enumerate(demand,1):
   v=np.full(n,speed,'f')
   beta=split(speed,lo,hi)
   h=guide(z,gain)
   target,w,r,frequency=execute(a,b,z,target,ph,v,h,beta)
   z=world.advance(target);ph+=np.float32(2*np.pi/30.)*frequency
   snapshot(i,z,v,h,w,r,beta)
 store.update(geometry=np.array([HULL]*n),config=c.copy(),phase0=phase,speed=np.full(n,demand.mean(),'f'),
              settings=np.tile([30,120,iterations,corrections],(n,1)))
 return store
