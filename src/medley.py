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
def release(z,mean,gate,v,rate=.2):
 # The speed that sets the mix when the hand-off follows the body. It is never below the
 # request. Between requests it only moves down, so the speed ripple of a stride cannot
 # hand control back. The measured forward speed is smoothed over about five decisions.
 forward=-(z[:,:,8]*MASS).sum(1)/MASS.sum()
 mean=(mean+np.float32(rate)*(forward-mean)).astype('f')
 return mean,np.maximum(v,np.minimum(gate,mean)).astype('f')
def gear(request,last,held):
 # Which running network has the body when there are two: the braking one from the first
 # falling request until the request next rises. It depends only on the speed demand.
 return np.where(request<last,True,np.where(request>last,False,held))
def execute(walker,runner,z,target,ph,v,h,beta):
 # The same mix is used for all 21 setpoints. By default it depends only on the speed demand.
 # With a body hand-off it is one value per trial, from release().
 if np.ndim(beta):beta=beta[:,None]
 w=walker.call(scan(z,target,v,ph,h)[0])
 r=runner.call(relay.observe(z,target,v,ph,h)[0])
 aw=command(target,w)
 ar=relay.servo(target,r)
 nxt=aw*(np.float32(1)-beta)+ar*beta
 if np.ndim(beta):beta=beta[:,0]
 hz=cadence(v)*(np.float32(1)-beta)+relay.freq(v)*beta
 return nxt,w,r,hz
def sample(walk,run,c,phase,demand,lo=.73,hi=1.10,gain=.18,iterations=224,corrections=22,threads=2,body=False,stop=None):
 assert HULL in ('outer','landing')
 a=load(walk);b=load(run);n=len(c);t=len(demand)
 braker=load(stop) if stop else None;held=False;prev=demand[0]
 target=rest(n);store={};ph=phase.copy()
 null=np.zeros((n,3),'f')
 def snapshot(j,z,v,h,w,r,beta):
  extra=dict(gate=gate,measured=mean) if body else {}
  if braker is not None:extra['gear']=np.full(n,held,'i')
  for k,x in dict(state=z,desired=target,clock=ph,pace=v,bearing=h,raw_walk=w,raw_run=r,
    info=sense(z,target,v,ph)[1],blend=np.full(n,beta,'f'),mode=np.zeros(n,'i'),impulse=null,**extra).items():
   if k not in store:store[k]=np.empty((n,t+1,*x.shape[1:]),x.dtype)
   store[k][:,j]=x
 with Batch(n,threads=threads,iterations=iterations,corrections=corrections) as world:
  z=world.reset(c,target)
  mean=gate=np.full(n,demand[0],'f')
  snapshot(0,z,np.full(n,demand[0],'f'),np.zeros(n,'f'),target*0.,target*0.,0.)
  for i,speed in enumerate(demand,1):
   v=np.full(n,speed,'f')
   if body:mean,gate=release(z,mean,gate,v);beta=split(gate,lo,hi)
   else:beta=split(speed,lo,hi)
   h=guide(z,gain)
   held=bool(gear(speed,prev,held));prev=speed
   target,w,r,frequency=execute(a,braker if braker is not None and held else b,z,target,ph,v,h,beta)
   z=world.advance(target);ph+=np.float32(2*np.pi/30.)*frequency
   snapshot(i,z,v,h,w,r,beta)
 store.update(geometry=np.array([HULL]*n),config=c.copy(),phase0=phase,speed=np.full(n,demand.mean(),'f'),
              settings=np.tile([30,120,iterations,corrections],(n,1)))
 return store
