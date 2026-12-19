"""Practice braking hard. The speed request can fall several times faster
than in brake.py. The 128 -> 96 -> 80 -> 21 network, its sensors, the reward
and the body are unchanged. No pushes or root edits.
"""
import numpy as np
import brake,train,relay,rollout
from brake import SOLVE
from course import evaluate
from env import up
from body import HULL
from medley import route
HARD=(1.2,5.5)                     # range of the faster falling requests in m/s² at full difficulty
class School(brake.School):
 def reset(self,mask):
  super().reset(mask);n=mask.sum()
  if not n:return
  u=min(1.,self.level*1.55);g=self.rng
  # Two of three attempts get a request that falls faster than any in brake.py.
  # The rest keep its gentle range, so the earlier skill stays in practice.
  hard=g.random(n)<.67;rate=self.brake[mask]
  rate[hard]=np.exp(g.uniform(np.log(HARD[0]),np.log(1.7+(HARD[1]-1.7)*u),hard.sum()))
  self.brake[mask]=rate
  self.limit[mask]=np.minimum(self.horizon,self.turn[mask]+(30*(self.cap[mask]-self.slow[mask])/rate).astype(int)+g.integers(32,93,n))

def validate(actor,stage=1.):
 n=18;c,_,phase=rollout.conditions(n,10592)
 values=[];length=[]
 # Every top speed meets both gentle and hard requests.
 drops=np.exp(np.linspace(np.log(.9),np.log(4.6),n))[np.random.default_rng(41).permutation(n)]
 for top,drop in zip(np.linspace(3.,5.34,n),drops):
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
  # The body has to be back at walking pace half a second after the request is.
  ok=alive and abs(end-.64)<.27 and flight>.092 and abs(peak-f['pace'][race].mean())<.82
  points=1.56*safe.mean()+alive*(1.28-.88*abs(end-.64)+.18*peak+.54*flight)+.74*ok-1.45*err
  rows.append([alive,peak,end,flight,err,ok,points])
 return np.mean(rows,0)
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 train.Walk=School;train.Agent=relay.Elastic;train.validate=validate
 train.valid_columns='upright peak end_speed flight speed_error passed score'
 train.rating=lambda res:res[-1];train.main()
