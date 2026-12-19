"""Practice accelerating and braking, then return to the walking envelope.
The requested speed and self-measured residual, not a gait sequence, drive
the same 128 -> 96 -> 80 -> 21 feedback network. No pushes or root edits.
"""
import numpy as np
import sprint,train,relay,rollout
from course import evaluate,nav_reward
from env import Batch,rest,SCALE,BASE,up
from body import HULL
from medley import route
SOLVE=(32,7)                       # solver iterations of the other landing-build sprint runs
class School(relay.Speed):
 def __init__(self,n,seed,threads,horizon):
  self.slow=np.zeros(n,'f');self.brake=np.zeros(n,'f');self.turn=np.zeros(n,'i');self.rate=np.zeros(n,'f')
  self.n=n;self.b=Batch(n,threads,*SOLVE);self.rng=np.random.default_rng(seed);self.horizon=horizon
  self.level=0.;self.phase=np.zeros(n,'f');self.v=self.phase.copy();self.cap=self.phase.copy();self.slope=self.phase.copy()
  self.ct=np.zeros(n,'i');self.limit=self.ct.copy();self.target=rest(n);self.time=self.ct.copy()
  self.reset(np.ones(n,bool))
 def reset(self,mask):
  super().reset(mask);n=mask.sum()
  if not n:return
  u=min(1.,self.level*1.55);g=self.rng
  self.v[mask]=g.uniform(.48,.79,n)
  cap=g.uniform(1.34+.61*u,3.34+2.07*u,n)
  short=g.random(n)<(.38-.16*u)
  cap[short]=g.uniform(.77,1.93,short.sum())
  top=g.random(n)<.21;cap[top]=g.uniform(3.94,5.32,top.sum())
  self.cap[mask]=cap;self.slope[mask]=g.uniform(.95,1.69,n)
  self.brake[mask]=g.uniform(.66,1.31+.39*u,n);self.slow[mask]=np.minimum(g.uniform(.49,.89,n),cap)
  self.time[mask]=g.integers(3,33,n)
  up_until=self.time[mask]+np.maximum(1,(30*(cap-self.v[mask])/self.slope[mask]).astype(int))
  self.turn[mask]=up_until+g.integers(4,46,n)
  self.limit[mask]=np.minimum(self.horizon,self.turn[mask]+(30*(cap-self.slow[mask])/self.brake[mask]).astype(int)+g.integers(32,93,n))
  self.rate[mask]=0.
 def observe(self):return relay.observe(self.b.out,self.target,self.v,self.phase)[0]
 def step(self,act):
  last=self.target;p=relay.servo(last,act)
  z=self.b.advance(p);self.ct+=1
  self.phase+=np.float32(2*np.pi/30.)*relay.freq(self.v);self.target=p
  o,r=relay.observe(z,p,self.v,self.phase)
  score,failed=fitness(z,o,r,last,p-last,self.level)
  out=failed|(self.ct>=self.limit)
  stats=(out.sum(),failed.sum(),self.ct[out].sum(),-z[out,0,1].sum(),-r[:,4].mean(),r[:,10:12].max(1).mean(),
   z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  v=np.where(self.ct<=self.turn,np.minimum(self.cap,self.v+(self.ct>=self.time)*self.slope/30.),
              np.maximum(self.slow,self.v-self.brake/30.)).astype('f')
  self.rate=(v-self.v)*30.;self.v=v
  o[:,0]=v
  if out.any():self.reset(out);o[out]=self.observe()[out]
  return o,score,out,stats

def fitness(z,o,r,last,change,level):
 walk,bad=nav_reward(z,o,r,last,change,level)
 # The parent's own running reward keeps its stride and arm drive, and matches its value network.
 run,failed=relay.force(z,o,r,last,change,level)
 speed=o[:,0];fast=np.clip((speed-.86)*1.06,0.,1.)
 u=np.clip((speed-1.72)*.53,0.,1.)
 score=(1.-fast)*walk+fast*run
 # Faster is no longer always better. Retain flight at pace but assign
 # high cost to overshooting a low target or dragging a supporting foot.
 err=-r[:,4]-speed
 contact=z[:,[4,9],13]
 clearance=np.clip(r[:,10:12].min(1)/.026,0,1)
 slip=np.minimum(2.,r[:,8:10]**2)
 glide=(contact.sum(1)==0)*(.52+.48*clearance)
 height=np.clip(.5+1.97*(r[:,10:12].max(1)-.095),0.,1.)
 tracking=2.36*np.exp(-(6.18-4.4*fast)*err**2)+.92*np.exp(-10.*r[:,3]**2)
 tracking-=np.minimum(3.2,1.57*np.square(err)+.26*np.abs(err))
 quality=.81*u*height+1.72*u*glide-.71*(slip*contact).sum(1)
 quality+=.36*np.exp(-11.*o[:,4]**2-16.*o[:,9]**2)
 quality-=.12*np.mean(np.square(change/SCALE),1)+.44*np.maximum(0.,abs(z[:,0,0])-.17)**2
 score+=.1*(quality+tracking)
 return score.astype('f'),failed|((fast<.25)&bad)

def validate(actor,stage=1.):
 n=18;c,_,phase=rollout.conditions(n,10592)
 values=[];length=[]
 for top,drop in zip(np.linspace(3.,5.34,n),np.linspace(.82,1.47,n)):
  v,ix=route(top=top,acc=1.42,hold=1.2,brake=drop)
  values.append(v[:round(ix[5]*30)]);length.append(ix)
 size=max(map(len,values))
 sp=np.stack([np.pad(x,(0,size-len(x)),mode='edge')for x in values],1)
 b=evaluate(actor,c,sp,np.zeros_like(sp),phase,3,False,relay.servo,relay.observe,relay.freq,iterations=SOLVE[0],corrections=SOLVE[1])
 rows=[]
 for i,ix in enumerate(length):
  f=rollout.episode(b,i);z=f['state'];forw=-f['info'][:,4];h=z[:,0,2]
  time=np.arange(len(z))/30.;race=(time>ix[2]+.44)&(time<ix[3]);slow=(time>ix[4]+.53)&(time<ix[5])
  air=(z[:,:,13].max(1)==0)&(f['info'][:,10:12].min(1)>.005)
  safe=(z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)==0)&(h>.74)&(up(z[:,1])>.59)
  alive=safe.all();peak=forw[race].mean();end=forw[slow].mean();flight=air[race].mean()
  err=np.minimum(np.abs(f['pace']-forw),2.).mean()
  ok=alive and abs(end-.64)<.27 and flight>.092 and abs(peak-f['pace'][race].mean())<.82
  points=1.56*safe.mean()+alive*(1.28-.88*abs(end-.64)+.18*peak+.54*flight)+.74*ok-1.45*err
  rows.append([alive,peak,end,flight,err,ok,points])
 return np.mean(rows,0)
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 train.Walk=School;train.Agent=relay.Elastic;train.validate=validate
 train.valid_columns='upright peak end_speed flight speed_error passed score'
 train.rating=lambda res:res[-1];train.main()
