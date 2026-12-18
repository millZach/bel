"""Learn steering, stopping and speed changes in response to commands."""
import os,json,time,sys,hashlib
import train,body,rollout
from course import *
from nerve import FlyPPO
class Navigate:
 def __init__(self,n,seed=32,threads=6,horizon=210):
  self.b=Batch(n,threads=threads,iterations=16,corrections=5)
  self.n=n;self.rng=np.random.default_rng(seed);self.horizon=horizon;self.level=0.
  for k in ['phase','v','vgoal','h','rate','rate_goal','acc','elapsed']:
   setattr(self,k,np.zeros(n,'f'))
  self.ct=np.zeros(n,'i');self.limit=self.ct.copy();self.change=self.ct.copy();self.target=rest(n)
  self.reset(np.ones(n,bool))
 def goal(self,mask):
  k=mask.sum()
  if not k:return
  g=self.rng;u=self.level
  stop=g.random(k)<(.15+.16*u)
  self.vgoal[mask]=np.where(stop,0.,g.uniform(.49-.20*u,.76+.29*u,k))
  rate=g.uniform(-1.,1.,k)*(.18+.68*u)
  self.rate_goal[mask]=np.where(stop|(g.random(k)<.18),0.,rate)
  self.change[mask]=self.ct[mask]+g.integers(40,110,k)
 def reset(self,dead):
  n=self.n;count=dead.sum()
  if not count:return
  u=self.level;g=self.rng
  def r(x):return g.uniform(-x,x,n)
  c=config(n,friction=.928+r(.074+.142*u),weight=1+r(.022+.034*u),strength=1+r(.025+.055*u),
    pitch=r(.016+.016*u),roll=r(.02+.011*u),yaw=r(.042+.14*u),vx=r(.052),vy=r(.054))
  self.phase[dead]=g.uniform(0,2*np.pi,count);self.h[dead]=0.
  self.ct[dead]=0;self.rate[dead]=0.;self.acc[dead]=0.
  self.goal(dead)
  self.v[dead]=np.minimum(self.vgoal[dead],.71)
  self.limit[dead]=g.integers(int(self.horizon*.65),self.horizon+1,count)
  self.target[dead]=BASE;self.b.reset(c,self.target,dead)
 def senses(self):
  return scan(self.b.out,self.target,self.v,self.phase,self.h,self.rate,self.acc)
 def observe(self):return self.senses()[0]
 def step(self,act):
  if getattr(body,'observe_flight',False)and hasattr(body,'capture_lanes'):body.network_draw=act[body.capture_lanes]
  last=self.target;target=command(last,act)
  n=self.n;g=self.rng
  impulse=None
  if self.level>.27:
   apply=(self.ct>18)&(g.random(n)<.009)
   if apply.any():
    impulse=np.zeros((n,3),'f');impulse[apply,:2]=g.uniform(-15,15,(apply.sum(),2))*self.level
  z=self.b.advance(target,impulse)
  self.ct+=1;self.target=target
  self.phase+=np.float32(2*np.pi/30)*cadence(self.v)
  o,r=self.senses()
  q,m=oriented(z,r,self.h)
  score,failed=nav_reward(q,o,m,last,target-last,self.level)
  ended=failed|(self.ct>=self.limit)
  stats=(ended.sum(),failed.sum(),self.ct[ended].sum(),-z[ended,0,1].sum(),-m[:,4].mean(),
   m[:,10:12].max(1).mean(),z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  self.goal((self.ct>=self.change)&(~ended))
  self.acc[:]=np.clip((self.vgoal-self.v)*30.,-1.27,1.27)
  self.v+=self.acc/30.;self.rate+=np.clip(self.rate_goal-self.rate,-.057,.057)
  self.h+=self.rate/30.
  if ended.any():self.reset(ended)
  return self.observe(),score,ended,stats

def report(record):
 z=record['state'];v=record['pace'][:,1:];h=record['bearing'][:,1:]
 n,T=v.shape;ch=record['info'][:,1:]
 x,y=rotate(ch[:,:,3],ch[:,:,4],h);actual=-y
 yaw=heading(z[:,1:].reshape(n*T,12,24)).reshape(n,T)
 diff=wrap(yaw-h)
 lost=(z[:,1:,0,2]<.74)|(z[:,1:,[0,1,2,3,5,6,7,8,10,11],13].max(2)>.5)
 up=np.cumprod(~lost,axis=1)
 speed=np.sqrt(x*x+y*y)
 stopping=(v<.01);moving=(v>.2)
 tracking=1.7*np.exp(-4*(actual-v)**2-4*x*x)+1.05*np.exp(-7*diff**2)
 tracking+=stopping*np.exp(-28*speed**2)
 cost=np.minimum(np.square(diff),.65)
 returns=((.7+tracking-cost)*up).sum(1)
 return np.stack([up[:,-1],(actual*up).sum(1)/30.,np.mean(np.abs(diff),1)*57.2958,
    np.mean(np.abs(actual-v),1),np.sum(speed*stopping,1)/np.maximum(1,stopping.sum(1)),
    np.mean(np.abs(x),axis=1),returns],axis=1)
def validation(actor,stage=1.):
 n=20;c,s,p=rollout.conditions(n,73927)
 v,a=profile(432,n,'validation')
 t=evaluate(actor,c,v,a,p,threads=4)
 return report(t).mean(0)
def start():
 if os.getenv('FL_SPIKE')=='1':
  body.observe_flight=True;train.Agent=FlyPPO
 train.Walk=Navigate;train.validate=validation
 train.valid_columns='standing progress heading_mae_deg speed_mae stop_velocity side_velocity return'
 train.rating=lambda r:r[-1]+45*r[0]-60*r[4]-1.5*r[2]
 train.main()
if __name__=='__main__':start()
