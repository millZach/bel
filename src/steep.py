"""Practice steeper slowdowns at the edge of what the body can follow.

The fastest falling request is not fixed in advance. It rises while the body
keeps up with it and comes back down when it cannot, so the network is always
asked for a little more than it can already do and never for the impossible.
halt.py asked for too much at once and the runner gave up sprinting. Same
128 -> 96 -> 80 -> 21 network, sensors, reward and body as brake.py.
"""
import numpy as np
import brake,halt,train,relay
from body import HULL
FLOOR,CAP,STEP=1.7,5.,.012          # range of the ceiling in m/s² and its change per update
class School(brake.School):
 def __init__(self,n,seed,threads,horizon):
  self.top=FLOOR;self.total=0.;self.count=0;self.falls=0;self.ends=0;self.updates=0
  super().__init__(n,seed,threads,horizon)
 @property
 def level(self):return self._level
 @level.setter
 def level(self,x):
  # The trainer sets the level once per update. Move the ceiling on what the last update measured.
  self._level=x
  if self.count<200:return
  lag=self.total/self.count;fall=self.falls/max(1,self.ends);self.updates+=1
  if lag<.30 and fall<.08:self.top=min(CAP,self.top+STEP)
  elif lag>.50 or fall>.15:self.top=max(FLOOR,self.top-STEP)
  if self.updates%20==0:print(f'CEILING {self.top:.3f} m/s2  lag {lag:.3f} m/s  falls {fall:.3f}',flush=True)
  self.total=0.;self.count=0;self.falls=0;self.ends=0
 def reset(self,mask):
  super().reset(mask);n=mask.sum()
  if not n:return
  g=self.rng
  # Half of the attempts brake near the ceiling. The rest keep the gentle range of brake.py.
  hard=g.random(n)<.5;rate=self.brake[mask]
  rate[hard]=g.uniform(.75*self.top,self.top,hard.sum())
  self.brake[mask]=rate
  # One attempt in three holds its top speed for up to 3.3 s, as the test does.
  hold=g.random(n)<.33;turn=self.turn[mask];turn[hold]+=g.integers(30,100,hold.sum());self.turn[mask]=turn
  self.limit[mask]=np.minimum(self.horizon,turn+(30*(self.cap[mask]-self.slow[mask])/rate).astype(int)+g.integers(32,93,n))
 def step(self,act):
  o,score,out,stats=super().step(act)
  # How far the body runs ahead of a request that is falling near the ceiling.
  near=(self.ct>self.turn)&(self.v>self.slow)&(self.brake>=.75*self.top)&~out
  self.total+=float(np.maximum(0.,-o[near,13]-o[near,0]).sum());self.count+=int(near.sum())
  self.falls+=int(stats[1]);self.ends+=int(stats[0])
  return o,score,out,stats
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 train.Walk=School;train.Agent=relay.Elastic;train.validate=halt.validate
 train.valid_columns='upright peak end_speed flight speed_error passed score'
 train.rating=lambda res:res[-1];train.main()
