"""A braking network behind the four-point start. The start network runs each
attempt from the blocks until the speed request first falls. From that decision
on this network has the body: slow down as fast as it can without falling, then
walk at the request.

It never controls the start or the sprint, so it cannot make a stop easier by
arriving slower. Same 128 -> 96 -> 80 -> 21 network, sensors and reward as
braker.py. The body starts still on four supports. No pushes or root edits.
"""
import os
import numpy as np
import brake,driveout,relay,train,velocity
from body import Batch,HULL,up,com
from learning import load
from medley import guide
LEAD=os.environ.get('FL_LEAD','runs/start01/0760.npz')     # the start network that brings the body up to speed
GAIN=(.33,.18)                                             # lane feedback for the start network and for this one, as in their tests
START=dict(top=6.45,offset=4.9,ramp=1.43)                  # the start network's tested speed request
TURN=tuple(int(x) for x in os.environ.get('FL_TURN','66,151').split(','))   # decisions after the release when the request falls
STRAIGHT=float(os.environ.get('FL_STRAIGHT','0'))        # optional cost of leaving the lane centre while this network has the body
def front(z,q,v,ph,t):return driveout.cue(z,q,v,ph,t,GAIN[0])[0]
def mine(z,q,v,ph):return relay.observe(z,q,v,ph,guide(z,GAIN[1]))[0]
def fallen(z,t):
 # Hands leave the track within the first quarter second. After that only the boots may touch.
 return (z[:,[0,1,2,3,5,7,8,10],13].max(1)>.5)|((t>7)&(z[:,[6,11],13].max(1)>.5))|((t>16)&(z[:,0,2]<.55))
class School:
 def __init__(self,n,seed,threads,horizon):
  self.n=n;self.horizon=horizon;self.level=0.
  self.rng=np.random.default_rng(seed);self.b=Batch(n,threads,*brake.SOLVE);self.lead=load(LEAD)
  def f(kind='f'):return np.zeros(n,kind)
  self.target=np.zeros((n,21),'f');self.phase=f();self.v=f();self.cap=f();self.offset=f();self.ramp=f()
  self.slow=f();self.brake=f();self.ct=f('i');self.turn=f('i');self.limit=f('i')
  self.reset(np.ones(n,bool))
 def reset(self,mask):
  m=mask.sum()
  if not m:return
  n=self.n;g=self.rng;u=min(1.,self.level*1.55);side=g.integers(0,2,n)
  c,q,ph=driveout.starts(n,int(g.integers(1,10000000)),5.95,.34,1.,side)
  self.b.reset(c,q,mask)
  self.target[mask]=q[mask];self.phase[mask]=ph[mask]
  self.ct[mask]=-g.integers(8,23,m)
  self.cap[mask]=g.uniform(6.,6.7,m);self.offset[mask]=g.uniform(4.75,5.05,m);self.ramp[mask]=g.uniform(1.25,1.6,m)
  self.v[mask]=self.offset[mask]
  # By default the request falls 2.2 to 5 s after the release, between about 8 and 24 m down the lane.
  turn=g.integers(*TURN,m);self.turn[mask]=turn
  # Three of four requests fall faster than the body can slow, up to a near step at full difficulty.
  rate=g.uniform(.66,1.7,m);hard=g.random(m)<.75
  rate[hard]=np.exp(g.uniform(np.log(1.),np.log(2.5+9.5*u),hard.sum()));self.brake[mask]=rate
  self.slow[mask]=g.uniform(.49,.89,m)
  # Leave time for the body to slow at 1.5 m/s² when the request falls faster than that.
  self.limit[mask]=np.minimum(self.horizon,turn+(30*(6.-self.slow[mask])/np.minimum(rate,1.5)).astype(int)+g.integers(32,93,m))
 def observe(self):
  z=self.b.out;t=np.maximum(self.ct,0)
  self.seen=front(z,self.target,self.v,self.phase,t)
  return mine(z,self.target,self.v,self.phase)
 def step(self,act):
  wait=self.ct<0;lead=(~wait)&(self.ct<self.turn)             # the request has not fallen yet: the start network decides
  last=self.target
  if lead.any():act=np.where(lead[:,None],self.lead.call(self.seen),act)
  p=relay.servo(last,act);p[wait]=last[wait]
  z=self.b.advance(p)
  hz=np.where(lead,velocity.freq(self.v),relay.freq(self.v))
  self.phase+=(~wait)*np.float32(2*np.pi/30.)*hz
  self.ct+=1;self.target=p;t=self.ct
  o,r=relay.observe(z,p,self.v,self.phase)
  score,failed=brake.fitness(z,o,r,last,p-last,self.level)
  own=~(wait|lead)
  if STRAIGHT:
   # Braking on one leg at a time swings the body off its line. Charge for the distance from the centre and the sideways speed.
   score=score-STRAIGHT*(np.minimum(1.,np.square(z[:,0,0]/.4))+.5*np.minimum(1.,np.square(r[:,3]/.5)))
  # Only this network's decisions are scored. A fall before the hand-off restarts the attempt.
  score=np.where(own,score,0.).astype('f');failed=np.where(own,failed,(~wait)&fallen(z,t))
  out=failed|(t>=self.limit)
  stats=(out.sum(),failed.sum(),t[out].sum(),-z[out,0,1].sum(),-r[:,4].mean(),r[:,10:12].max(1).mean(),
   z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  rise=np.minimum(self.cap,self.offset+np.maximum(0,t)*self.ramp/30.)
  self.v=np.where(t<self.turn,rise,np.maximum(self.slow,self.v-self.brake/30.)).astype('f')
  self.reset(out)
  return self.observe(),score,out,stats
def trial(lead,learner,c,q,ph,turn,drop,slow=.64,hold=21,tail=105,iterations=brake.SOLVE[0],corrections=brake.SOLVE[1],threads=3):
 """One placement per start. The start network decides for `turn` decisions after the release,
 then the request falls at `drop` m/s² and the learner has the body."""
 n=len(c);ph=ph.copy();turn=np.broadcast_to(turn,(n,)).astype(int);drop=np.broadcast_to(drop,(n,)).astype('f')
 steps=int(turn.max()+np.max(30*(START['top']-slow)/np.minimum(drop,1.5))+tail)
 state=np.empty((n,steps+1,12,24),'f');pace=np.zeros((n,steps+1),'f');desired=np.empty((n,steps+1,21),'f')
 with Batch(n,threads,iterations,corrections) as b:
  z=b.reset(c,q)
  for j in range(hold):z=b.advance(q)
  state[:,0]=z;desired[:,0]=q;v=np.full(n,START['offset'],'f')
  for t in range(steps):
   first=t<turn
   v=np.where(first,np.minimum(START['top'],START['offset']+t*START['ramp']/30.),np.maximum(slow,v-drop/30.)).astype('f')
   a=np.where(first[:,None],lead.call(front(z,q,v,ph,np.minimum(t,turn))),learner.call(mine(z,q,v,ph)))
   q=relay.servo(q,a);z=b.advance(q)
   ph+=np.float32(2*np.pi/30.)*np.where(first,velocity.freq(v),relay.freq(v))
   state[:,t+1]=z;pace[:,t+1]=v;desired[:,t+1]=q
 return dict(state=state,pace=pace,desired=desired,turn=turn,drop=drop)
def grade(b,slow=.64):
 rows=[]
 for z,turn,drop in zip(b['state'],b['turn'],b['drop']):
  y=com(z)[:,1]
  forw=-np.gradient(y)*30.;t=np.arange(len(z))
  bad=fallen(z,t)|((t>30)&((z[:,0,2]<.74)|(up(z[:,1])<.59)))
  safe=~bad;alive=safe.all()
  mean=np.convolve(forw,np.ones(5)/5.,'same');entry=mean[turn-3]
  below=np.flatnonzero(mean[turn:]<=1.)
  took=below[0]/30. if len(below) else 9.
  far=float(y[turn]-y[turn+below[0]]) if len(below) else 99.
  decel=(entry-1.)/max(took,.1)
  after=(t>turn+30*took+24)&(t<turn+30*took+66)
  end=forw[after].mean() if after.any() else 9.
  ok=alive and decel>.8*min(drop,2.5) and abs(end-slow)<.27
  points=1.56*safe.mean()+alive*(1.+.5*min(decel,4.)-.88*min(1.,abs(end-slow)))+.74*ok
  rows.append([alive,entry,end,decel,far if alive else np.nan,ok,points])
 return np.array(rows)
def validate(actor,stage=1.):
 n=18;c,q,ph=driveout.starts(n,7526,spread=.34,side=np.arange(n)%2)
 # Every hand-off time meets gentle requests, hard ones and near steps.
 drops=np.exp(np.linspace(np.log(.9),np.log(12.),n))[np.random.default_rng(43).permutation(n)]
 b=trial(load(LEAD),actor,c,q,ph,np.linspace(72,138,n).astype(int),drops)
 r=grade(b);r[:,4]=np.nan_to_num(r[:,4],nan=9.)
 return r.mean(0)
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 print('BLOCKSTOP start network',LEAD,'request falls at decisions',TURN,'lane cost',STRAIGHT,flush=True)
 train.Walk=School;train.Agent=relay.Elastic;train.validate=validate
 train.valid_columns='upright entry_speed end_speed slowing distance passed score'
 train.rating=lambda res:res[-1];train.main()
