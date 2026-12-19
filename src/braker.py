"""A braking network. The sprint network runs each attempt until the speed
request first falls. From that decision on this network has the body: slow
down as fast as it can without falling, then walk at the request.

It never controls the sprint, so it cannot make a stop easier by arriving
slower. That is what halt.py, hardstop.py and steep.py each learned to do.
Same 128 -> 96 -> 80 -> 21 network, sensors, reward and body as brake.py.
No pushes or root edits.
"""
import os
import numpy as np
import brake,hardstop,train,relay
from body import HULL
from learning import load
from medley import gear
LEAD=os.environ.get('FL_LEAD','runs/brake01/best.npz')      # the sprint network that brings the body up to speed
class Pair:
 """The sprint network, then the braking network once the request falls, as in the test."""
 def __init__(self,lead,learner):self.lead=lead;self.learner=learner;self.last=None
 def call(self,o):
  d=o[:,0].copy()
  self.held=np.zeros(len(d),bool) if self.last is None else gear(d,self.last,self.held)
  self.last=d
  return np.where(self.held[:,None],self.learner.call(o),self.lead.call(o))
class School(brake.School):
 def __init__(self,n,seed,threads,horizon):
  self.lead=load(LEAD);self.seen=None
  super().__init__(n,seed,threads,horizon)
 def reset(self,mask):
  super().reset(mask);n=mask.sum()
  if not n:return
  u=min(1.,self.level*1.55);g=self.rng
  # Half of the attempts reach the top of the speed range. Every attempt holds its
  # speed for 1 to 3.3 s, long enough for the sprint network to get there.
  fast=g.random(n)<.5;cap=self.cap[mask];cap[fast]=g.uniform(3.94,5.32,fast.sum());self.cap[mask]=cap
  rise=self.time[mask]+np.maximum(1,(30*(cap-self.v[mask])/self.slope[mask]).astype(int))
  turn=rise+g.integers(30,100,n);self.turn[mask]=turn
  # Three of four requests fall faster than any in brake.py, up to a near step at full difficulty.
  hard=g.random(n)<.75;rate=self.brake[mask]
  rate[hard]=np.exp(g.uniform(np.log(1.),np.log(2.5+9.5*u),hard.sum()));self.brake[mask]=rate
  # Leave time for the body to slow at 1.5 m/s² when the request falls faster than that.
  self.limit[mask]=np.minimum(self.horizon,turn+(30*(cap-self.slow[mask])/np.minimum(rate,1.5)).astype(int)+g.integers(32,93,n))
 def observe(self):
  self.seen=super().observe();return self.seen
 def step(self,act):
  lead=self.ct<=self.turn                      # the request has not fallen yet: the sprint network decides
  if lead.any():act=np.where(lead[:,None],self.lead.call(self.seen),act)
  o,score,out,stats=super().step(act)
  self.seen=o
  return o,score,out,stats
def validate(actor,stage=1.):return hardstop.validate(Pair(load(LEAD),actor))
if __name__=='__main__':
 if HULL!='landing':raise ValueError('use FL_LAND=1')
 print('BRAKER sprint network',LEAD,flush=True)
 train.Walk=School;train.Agent=relay.Elastic;train.validate=validate
 train.valid_columns='upright peak end_speed flight slowing passed score'
 train.rating=lambda res:res[-1];train.main()
