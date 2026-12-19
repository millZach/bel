"""Stage 1 of the obstacle course: one continuous run down a flat lane.

Four-point start, sprint, stop inside the box, walk on, run again, slow down,
cross the line, turn round and stop. Each change is triggered by where the
body is or how fast it moves, one trial at a time. The networks receive a
speed request and a heading request only. No reset, push or dynamic-body
override between controllers.
"""
from pathlib import Path
import numpy as np
import driveout,relay,velocity
from course import Batch,HULL,cadence,scan,command,MASS
from body import com
from medley import guide,split
from learning import load
SPRINT,BRAKE,HALT,WALK,RUN,EASE,TURN,STOP,DONE=range(9)
STAGES='sprint brake halt walk run ease turn stop done'.split()
NETS=dict(start='runs/start01/0760.npz',walk='runs/nav01/best.npz',run='runs/brake01/best.npz',
          stop='runs/blockstop03/0560.npz',ease='runs/braker02/best.npz')
PLAN=dict(top=6.45,offset=4.9,ramp=1.43,lead=.33,   # the start network's tested request and lane feedback
 gain=.18,lo=.73,hi=1.10,slow=.64,                  # lane feedback, hand-off speeds and walking pace of the transition tests
 box=10.,drop=3.,calm=.9,fade=.5,rest=3.,           # brake at this distance, request falls at this rate, stop once the body is this slow
 pause=.6,timed=0.,hand=.6,                         # walk this long before the stop. Optional: hand over by the clock in this time
 rise=.66,stroll=2.,pace=5.18,acc=1.42,             # walk on, then run again
 ease=36.,soft=2.,line=49.,                         # slow down for the finish, turn once past this distance
 arc=6.4,pivot=.64,settle=.3,tail=3.)               # the turn, then the final stop
class Plan:
 """Speed and heading requests for every trial, from the measured state alone."""
 def __init__(self,n,**kw):
  unknown=set(kw)-set(PLAN);assert not unknown,unknown
  self.p=dict(PLAN,**kw);self.n=n
  self.stage=np.zeros(n,'i');self.mark=np.zeros(n,'i')
  self.v=np.full(n,self.p['offset'],'f');self.mean=np.zeros(n,'f');self.gate=self.v.copy()
  self.side=np.zeros(n,'f');self.entry=np.zeros(n,'f');self.y0=None
  self.walk=self.p['pause']+self.p['hand']*bool(self.p['timed'])
 def step(self,z,t):
  # `t` counts decisions since the release. Distance is how far the centre of mass has come.
  p=self.p;s=self.stage;y=com(z)[:,1]
  if self.y0 is None:self.y0=y.copy()
  far=self.y0-y
  forward=-(z[:,:,8]*MASS).sum(1)/MASS.sum()
  self.mean=(self.mean+np.float32(.2)*(forward-self.mean)).astype('f')      # forward speed smoothed over about five decisions
  age=t-self.mark;new=s.copy()
  def after(*seconds):return age>=round(30*sum(seconds))
  new[(s==SPRINT)&(far>=p['box'])]=BRAKE
  new[(s==BRAKE)&(self.mean<=p['calm'])]=HALT
  new[(s==HALT)&after(self.walk,p['fade'],p['rest'])]=WALK
  new[(s==WALK)&after(p['rise'],p['stroll'])]=RUN
  new[(s==RUN)&(far>=p['ease'])]=EASE
  new[(s==EASE)&(far>=p['line'])&(self.mean<=1.)]=TURN
  new[(s==TURN)&after(p['arc'],p['settle'])]=STOP
  new[(s==STOP)&after(p['fade'],p['tail'])]=DONE
  moved=new!=s;self.mark[moved]=t;self.stage=new
  v=self.v;walking=(t-self.mark)<round(30*self.walk)                # a few steps at walking pace before the stop
  v=np.select([new==SPRINT,new==BRAKE,new==HALT,new==WALK,new==RUN,new==EASE,new==TURN],
   [np.minimum(p['top'],p['offset']+t*p['ramp']/30.),np.maximum(p['slow'],v-p['drop']/30.),
    np.where(walking,np.maximum(p['slow'],v-p['drop']/30.),np.maximum(0.,v-p['slow']/(30.*p['fade']))),np.minimum(p['slow'],v+p['slow']/(30.*p['rise'])),
    np.minimum(p['pace'],v+p['acc']/30.),np.maximum(p['slow'],v-p['soft']/30.),v+np.clip(p['pivot']-v,-.02,.02)],
   np.maximum(0.,v-p['pivot']/(30.*p['fade']))).astype('f')
  self.v=v
  # The mix follows the body down and the request up, as in the transition tests.
  self.gate=np.maximum(v,np.minimum(self.gate,self.mean)).astype('f')
  beta=split(self.gate,p['lo'],p['hi'])
  if p['timed']:
   # The braking network keeps the body until it walks, then hands over by the clock instead of by measured speed.
   u=np.clip((t-self.mark-30.*p['pause'])/max(1.,30.*p['hand']),0.,1.)
   beta=np.select([new==BRAKE,new==HALT],[1.,1.-u*u*(3.-2.*u)],beta).astype('f')
  lane=guide(z,p['gain'])
  begun=moved&(new==TURN)
  # Turn towards the lane centre.
  self.side[begun]=np.where(z[begun,0,0]>0.,-1.,1.);self.entry[begun]=lane[begun]
  u=np.clip((t-self.mark)/(30.*p['arc']),0.,1.);u=u*u*(3.-2.*u)
  about=self.side*np.pi
  h=np.select([new==SPRINT,new<TURN,new==TURN],[guide(z,p['lead']),lane,self.entry+(about-self.entry)*u],about).astype('f')
  return v,h,beta,new.copy()
def crew(nets=None):
 nets=dict(NETS,**(nets or {}))
 return [load(nets[k]) if isinstance(nets[k],(str,Path)) else nets[k] for k in ('start','walk','run','stop','ease')]
def decide(actors,plan,z,q,ph,t):
 """One 30 Hz decision for every trial: 21 requested angles and the next clock."""
 start,walker,runner,stop,ease=actors
 v,h,beta,stage=plan.step(z,t)
 o=relay.observe(z,q,v,ph,h)[0]
 first=start.call(driveout.cue(z,q,v,ph,t,plan.p['lead'])[0])
 fast=np.select([(stage==SPRINT)[:,None],((stage==BRAKE)|(stage==HALT))[:,None],((stage==WALK)|(stage==RUN))[:,None]],
  [first,stop.call(o),runner.call(o)],ease.call(o)).astype('f')
 w=walker.call(scan(z,q,v,ph,h)[0])
 mix=beta[:,None];one=np.float32(1)
 nxt=(command(q,w)*(one-mix)+relay.servo(q,fast)*mix).astype('f')
 hz=cadence(v)*(one-beta)+np.where(stage==SPRINT,velocity.freq(v),relay.freq(v))*beta
 clock=(ph+np.float32(2*np.pi/30.)*hz).astype('f')
 return nxt,clock,dict(pace=v,bearing=h,blend=beta,stage=stage,gate=plan.gate.copy(),measured=plan.mean.copy(),raw_walk=w,raw_fast=fast)
def run(c,q,ph,nets=None,hold=21,limit=75.,iterations=224,corrections=22,threads=4,**kw):
 """One placement per trial. A trial that falls stays in its world to the end."""
 assert HULL=='landing'
 actors=crew(nets);n=len(c);plan=Plan(n,**kw);ph=ph.astype('f').copy();steps=round(limit*30);total=hold+steps;store={}
 def keep(j,**d):
  for k,x in d.items():
   if k not in store:store[k]=np.zeros((n,total+1,*x.shape[1:]),x.dtype)
   store[k][:,j]=x
 zero=np.zeros(n,'f');blank=np.zeros((n,21),'f');push=np.zeros((n,3),'f');last=total
 with Batch(n,threads=threads,iterations=iterations,corrections=corrections) as b:
  z=b.reset(c,q)
  for j in range(hold+1):
   if j:z=b.advance(q)
   keep(j,state=z,desired=q,clock=ph,pace=zero,bearing=zero,blend=zero,stage=np.full(n,-1,'i'),gate=zero,measured=zero,
        raw_walk=blank,raw_fast=blank,mode=np.full(n,5,'i'),impulse=push)
  down=np.zeros(n,'i')
  for t in range(steps):
   q,ph,record=decide(actors,plan,z,q,ph,t)
   z=b.advance(q)
   keep(hold+t+1,state=z,desired=q,clock=ph,mode=np.zeros(n,'i'),impulse=push,**record)
   # Stop recording once every trial has finished or has lain on the ground for two seconds.
   down=np.where(z[:,0,2]<.5,down+1,0)
   if ((plan.stage==DONE)|(down>=60)).all():last=hold+t+1;break
 store={k:x[:,:last+1].copy() for k,x in store.items()}
 store.update(geometry=np.array([HULL]*n),config=c.copy(),phase0=store['clock'][:,0].copy(),hold=np.full(n,hold,'i'),
  speed=np.full(n,plan.p['top'],'f'),settings=np.tile([30,120,iterations,corrections],(n,1)))
 return store,plan.p
