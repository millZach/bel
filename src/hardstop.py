"""Brake as hard as the body allows, however fast the request drops.

The request the network sees can fall at any rate, down to a single step.
The reward follows a reference that falls no faster than a set deceleration.
Carrying speed into a stop is then never punished by itself, which is what
made halt.py give up sprinting. Same 128 -> 96 -> 80 -> 21 network, sensors
and body. No pushes or root edits.
"""
import os
import numpy as np
import brake,train,relay,rollout
from brake import SOLVE,fitness
from course import evaluate
from env import up
from body import HULL
from medley import route
# Deceleration of the reward's reference in m/s² at the start and at full difficulty.
LIMIT=(1.7,float(os.environ.get('FL_STOP','3.5')))
class School(brake.School):
 def __init__(self,n,seed,threads,horizon):
  self.ref=np.zeros(n,'f')
  super().__init__(n,seed,threads,horizon)
 def ceiling(self):return LIMIT[0]+(LIMIT[1]-LIMIT[0])*min(1.,self.level*1.55)
 def reset(self,mask):
  super().reset(mask);n=mask.sum()
  if not n:return
  g=self.rng
  # Three of five attempts get a request that falls faster than any in brake.py, up to a step.
  hard=g.random(n)<.6;rate=self.brake[mask]
  rate[hard]=np.exp(g.uniform(np.log(1.2),np.log(40.),hard.sum()))
  self.brake[mask]=rate
  # One attempt in three holds its top speed for up to 3.3 s, as the test does.
  hold=g.random(n)<.33;turn=self.turn[mask];turn[hold]+=g.integers(30,100,hold.sum());self.turn[mask]=turn
  body=np.minimum(rate,self.ceiling())                       # the body needs this long, whatever the request does
  self.limit[mask]=np.minimum(self.horizon,turn+(30*(self.cap[mask]-self.slow[mask])/body).astype(int)+g.integers(32,93,n))
  self.ref[mask]=self.v[mask]
 def step(self,act):
  last=self.target;p=relay.servo(last,act)
  z=self.b.advance(p);self.ct+=1
  self.phase+=np.float32(2*np.pi/30.)*relay.freq(self.v);self.target=p
  o,r=relay.observe(z,p,self.v,self.phase)
  # Score the motion against the reachable reference, not the raw request.
  score,failed=fitness(z,*relay.observe(z,p,self.ref,self.phase),last,p-last,self.level)
  out=failed|(self.ct>=self.limit)
  stats=(out.sum(),failed.sum(),self.ct[out].sum(),-z[out,0,1].sum(),-r[:,4].mean(),r[:,10:12].max(1).mean(),
   z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  v=np.where(self.ct<=self.turn,np.minimum(self.cap,self.v+(self.ct>=self.time)*self.slope/30.),
              np.maximum(self.slow,self.v-self.brake/30.)).astype('f')
  self.ref=np.maximum(v,self.ref-self.ceiling()/30.).astype('f')
  self.rate=(v-self.v)*30.;self.v=v
  o[:,0]=v
  if out.any():self.reset(out);o[out]=self.observe()[out]
  return o,score,out,stats

def validate(actor,stage=1.):
 n=18;c,_,phase=rollout.conditions(n,10592)
 values=[];length=[]
 # Every top speed meets gentle requests, hard ones and near steps.
 drops=np.exp(np.linspace(np.log(.9),np.log(12.),n))[np.random.default_rng(41).permutation(n)]
 for top,drop in zip(np.linspace(3.4,5.34,n),drops):
  v,ix=route(top=top,acc=1.42,hold=2.,brake=drop)
  values.append(np.concatenate([v[:round(ix[4]*30)],np.full(105,.64,'f')]));length.append(ix)
 size=max(map(len,values))
 sp=np.stack([np.pad(x,(0,size-len(x)),mode='edge')for x in values],1)
 b=evaluate(actor,c,sp,np.zeros_like(sp),phase,3,False,relay.servo,relay.observe,relay.freq,iterations=SOLVE[0],corrections=SOLVE[1])
 rows=[]
 for i,(ix,drop) in enumerate(zip(length,drops)):
  f=rollout.episode(b,i);z=f['state'];forw=-f['info'][:,4];h=z[:,0,2]
  time=np.arange(len(z))/30.;race=(time>ix[2]+.44)&(time<ix[3])
  air=(z[:,:,13].max(1)==0)&(f['info'][:,10:12].min(1)>.005)
  safe=(z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)==0)&(h>.74)&(up(z[:,1])>.59)
  alive=safe.all();peak=forw[race].mean();flight=air[race].mean()
  # Time for the body to come down to 1 m/s once the request starts to fall.
  start=round(ix[3]*30);mean=np.convolve(forw,np.ones(5)/5.,'same');below=np.flatnonzero(mean[start:]<=1.)
  took=below[0]/30. if len(below) else 9.
  decel=(peak-1.)/max(took,.1)
  after=(time>ix[3]+took+.8)&(time<ix[3]+took+2.2)
  end=forw[after].mean() if after.any() else 9.
  ok=alive and flight>.092 and abs(peak-f['pace'][race].mean())<.82 and decel>.8*min(drop,2.5) and abs(end-.64)<.27
  points=1.56*safe.mean()+alive*(1.+.35*peak+.54*flight+.5*min(decel,4.)-.88*min(1.,abs(end-.64)))+.74*ok
  rows.append([alive,peak,end,flight,decel,ok,points])
 return np.mean(rows,0)
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 print('HARDSTOP reference falls at',LIMIT[0],'to',LIMIT[1],'m/s2',flush=True)
 train.Walk=School;train.Agent=relay.Elastic;train.validate=validate
 train.valid_columns='upright peak end_speed flight slowing passed score'
 train.rating=lambda res:res[-1];train.main()
