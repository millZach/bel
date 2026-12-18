"""Learn alternating running by trial and error. Flight requires both feet
clear of the terrain. No impulses applied, and no changes to gravity or power.
"""
import os,sys,json,hashlib
import numpy as np
from env import *
import train,rollout
from course import evaluate
from learning import load
from rollout import footfalls,episode
SPEED_SCALE=SCALE*np.array([1.25,1.,1.15]+[1.29,1.,1.1,1.28,1.13,1.,1.48,1.,1.38]*2,'f')
def cmd(last,a):
 return last+np.float32(.48)*(np.clip(BASE+SPEED_SCALE*np.clip(a,-2.5,2.5),LO,HI)-last)
def freq(v):return np.minimum(1.86,.684+.398*v)
def observe(z,target,v,phase,*other):
 o,r=sense(z,target,v,phase)
 o[:,0]=np.clip(v,.0,3.6)
 return o,r
def fitness(z,o,r,last,change,u):
 v=o[:,0];x,y,dz=r[:,3],-r[:,4],r[:,5]
 fast=np.clip((v-.92)*1.24,0.,1.)
 rate=np.exp(-1.65*np.square(v-y)-3.*x*x)
 heading=.5*(o[:,8]+o[:,22])
 hip=z[:,0,2];tilt=(1.-o[:,6])+.58*(1.-o[:,11])
 stable=np.exp(-4.*tilt-6.*(heading+1.)-12.*np.square(hip-1.005))
 soles=np.maximum(0.,r[:,10:12]);contact=z[:,[4,9],13];count=contact.sum(1)
 ph=o[:,1:2]*np.array([1.,-1.],'f')
 swing=np.clip((ph+.01)*1.85,0,1)
 stance=np.clip((-ph-.27)*2.8,0,1)
 transition=np.clip((.49-abs(o[:,1]))*3.6,0.,1.)
 air=np.minimum(1.,soles.min(1)/.035)
 glide=((count==0)*.54+.46*air)*transition
 support=(contact*stance).sum(1)
 clearance=(np.minimum(1.,soles/(.077+.044*fast[:,None]))*swing).sum(1)
 drag=(np.minimum(1.,r[:,8:10]**2)*contact).sum(1)
 stride=z[:,9,1]-z[:,4,1]
 goal=np.minimum(.815,.49*v/freq(v))
 timing=np.exp(-4.4*(stride+goal*o[:,2])**2)
 arm=np.exp(-2.*(o[:,107]-o[:,125]-1.08*stride)**2)
 alignment=np.exp(-16.*(z[:,9,0]-z[:,4,0]-.245)**2)
 pitch=np.exp(-3.*(o[:,10]+.07*v)**2)
 balance=(o[:,15:21]**2).mean(1)
 effort=(change/SPEED_SCALE)**2
 cost=.26*drag+.30*balance+.044*np.mean(o[:,49:70]**2,1)+.16*np.mean(effort,1)
 cost+=.012*r[:,7]+.000014*r[:,6]+.018*np.mean(o[:,28:49]**2,1)+.081*dz*dz
 cost+=.25*fast*(count==2)+.076*(2.-o[:,98]-o[:,116])+.12*np.maximum(0.,abs(z[:,0,0])-.33)**2
 cost+=1.1*np.sum(np.maximum(0.,soles-.305)**2,axis=1)
 bad=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 done=bad|(hip<.685)|(o[:,6]<.52)|(o[:,11]<.48)|(heading>-.39)|(r[:,16]>.052)
 raw=.22+2.24*rate+1.03*np.clip(y,-.5,v+.11)+.49*stable+.25*support+.61*clearance
 raw+=.48*timing+.18*arm+.12*alignment+.12*pitch+(1.28+.34*u)*glide*fast
 score=.10*(raw-np.minimum(2.8,cost*(.58+.42*u)))-.97*done
 return score.astype('f'),done
class School:
 def __init__(self,n,seed=37,threads=6,horizon=190):
  self.n=n;self.b=Batch(n,threads,16,5);self.rng=np.random.default_rng(seed);self.horizon=horizon
  self.level=0.;self.phase=np.zeros(n,'f');self.v=self.phase.copy();self.cap=self.phase.copy();self.slope=self.phase.copy()
  self.ct=np.zeros(n,'i');self.limit=self.ct.copy();self.target=rest(n);self.time=self.ct.copy()
  self.reset(np.ones(n,bool))
 def reset(self,mask):
  n=self.n;m=mask.sum()
  if not m:return
  g=self.rng;u=self.level
  def r(scale):return g.uniform(-scale,scale,n)
  c=config(n,friction=.925+r(.046+.107*u),weight=1+r(.017+.034*u),strength=1+r(.02+.042*u),
        pitch=r(.016+.017*u),roll=r(.015+.014*u),yaw=r(.026+.027*u),vx=r(.06),vy=-g.uniform(.008,.081,n))
  self.ct[mask]=0;self.limit[mask]=g.integers(int(.7*self.horizon),self.horizon+1,m)
  self.phase[mask]=g.uniform(-np.pi,np.pi,m)
  self.v[mask]=g.uniform(.51,.78,m)
  pace=np.clip(1.52*u,0.,1.)
  self.cap[mask]=g.uniform(.86+1.19*pace,1.21+1.35*pace,m)
  self.slope[mask]=g.uniform(.46,1.25,m)
  self.time[mask]=g.integers(1,20,m)
  self.target[mask]=BASE;self.b.reset(c,self.target,mask)
 def observe(self):return observe(self.b.out,self.target,self.v,self.phase)[0]
 def step(self,act):
  last=self.target;p=cmd(last,act)
  z=self.b.advance(p);self.ct+=1
  self.phase+=np.float32(2*np.pi/30)*freq(self.v);self.target=p
  o,r=observe(z,p,self.v,self.phase)
  score,failed=fitness(z,o,r,last,p-last,self.level)
  out=failed|(self.ct>=self.limit)
  stats=(out.sum(),failed.sum(),self.ct[out].sum(),-z[out,0,1].sum(),-r[:,4].mean(),r[:,10:12].max(1).mean(),
   z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  self.v=np.minimum(self.cap,self.v+(self.ct>=self.time)*self.slope/30.)
  o[:,0]=self.v
  if out.any():self.reset(out);o[out]=self.observe()[out]
  return o,score,out,stats

def race(model,n=18,seed=2065,pace=2.25,seconds=8.,threads=4,variation=1.,acc=.86):
 c,s,p=rollout.conditions(n,seed,variation=variation)
 v=np.minimum(np.broadcast_to(pace,(n,)),.61+np.maximum(0.,np.arange(round(seconds*30))/30.-.45)[:,None]*acc).astype('f')
 return evaluate(model,c,v,np.zeros_like(v),p,threads,False,cmd,observe,freq)
def assess(r):
 z=r['state'];t0=int(min(3.2*30,len(z)*.49));m=z[t0:];n=len(m)
 vel=r['info'][t0:,4];s=r['info'][t0:,10:12]
 contact=m[:,[4,9],13].sum(1)
 bad=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 air=(contact==0)&(s.min(1)>.005)
 edges=np.diff(np.r_[False,air,False].astype(int))
 sizes=np.flatnonzero(edges<0)-np.flatnonzero(edges>0)
 strides=[v for v in footfalls(r,min_air=3,min_step=.12,min_z=.025)[0] if v[0]>=t0]
 speed=float(-vel.mean());sec=(n-1)/30.
 trust=not bad.any()and z[:,0,2].min()>.70 and up(z[:,1]).min()>.52
 flights=int((sizes>=2).sum())
 passed=trust and speed>=1.85 and len(strides)>=int(2.25*sec) and flights>=max(3,int(1.25*sec)) and air.mean()>.095
 rate=np.exp(-1.48*(vel+r['pace'][t0:])**2).mean()
 score=0. if not trust else speed+1.04*rate+min(.65,2.15*air.mean())+.35*passed+.15*min(1.,len(strides)/(2.6*sec))
 return dict(success=int(passed),upright=int(trust),speed=speed,metres=float(z[0,0,1]-z[-1,0,1]),lateral=float(abs(z[-1,0,0])),
  flight_share=float(air.mean()),flights=flights,longest_air_s=float(sizes.max(initial=0)/30.),footfalls=len(strides),
  peak_swing=float(s.max()),score=float(score),peak_gap_mm=float(z[:,:,22].max()*1000),peak_torque=float(abs(z[:,:,16:19]).max()))
def validation(actor,stage=1.):
 b=race(actor,n=16,seconds=7.,pace=np.linspace(1.86,2.40,16))
 rows=[assess(episode(b,i))for i in range(16)]
 return np.mean([[r[k]for k in 'upright speed lateral footfalls flight_share peak_swing score'.split()]for r in rows],axis=0)
if __name__=='__main__':
 train.Walk=School;train.validate=validation
 train.valid_columns='upright speed lateral footfalls flight_share peak_swing score'
 train.rating=lambda r:r[-1]+.25*r[0]-.09*r[2]
 train.main()
