"""Progressively increase top-speed requests and recover the heel higher.
The actor is unchanged in size. The two speed signals retain their full
range beyond 5 m/s, and the cadence clock can reach 2.34 cycles/s.
"""
import power
from power import *
from course import rotate,scan
from learning import load
def freq(speed):
 return np.minimum(2.34,.685+.382*np.minimum(speed,2.12)+.224*np.maximum(0.,np.minimum(4.80,speed)-2.12)+.151*np.maximum(0.,speed-4.80))
def observe(z,target,v,ph,angle=None,*other):
 if angle is None:o,r=sense(z,target,v,ph);vx,vy=r[:,3:5].T
 else:
  o,r=scan(z,target,v,ph,angle)
  vx,vy=rotate(r[:,3],r[:,4],angle)
 o[:,0]=v;o[:,12]=vx;o[:,13]=vy
 return o,r
def race(model,n=18,seed=2065,pace=5.40,seconds=9.,threads=4,variation=1.,acc=1.43):
 c,s,p=rollout.conditions(n,seed,variation=variation)
 v=np.minimum(np.broadcast_to(pace,(n,)),.61+np.maximum(0.,np.arange(round(seconds*30))/30.-.38)[:,None]*acc).astype('f')
 return evaluate(model,c,v,np.zeros_like(v),p,threads,False,servo,observe,freq)
class Elastic(Drive):
 def regularize(self,x,mu):
  g=super().regularize(x,mu)
  # A soft training loss for folding a trailing leg that has left the
  # ground. A loaded leg has no flexion penalty. No changes to inference.
  fast=np.clip((x[:,0]-1.54)*.48,0.,1.)
  for j,o in ((3,91),(12,109)):
   knee=j+3
   uncurl=BASE[knee]+sprint.SPEED_SCALE[knee]*mu[:,knee]
   rising=np.clip(x[:,o+12]*1.8+.46,0.,1.)
   rear=np.clip((x[:,o+1]-.14)*1.85,0.,1.)
   trigger=(1.-x[:,o+4])*fast*rear*rising
   g[:,knee]=.102*trigger*np.clip((uncurl-2.13)/.61,-1.52,0.)
   # Keep the fitted gauntlet outside the bulky thigh covers as it passes.
   side=1. if j==3 else -1.
   roll=j+7
   width=-side*x[:,o+15]/1.6
   near=np.clip((.385-abs(x[:,o+16])/1.6)*5.,0.,1.)
   goal=.32+.046*near+.068*np.clip((.365-width)/.068,0.,1.)*near
   requested=side*(BASE[roll]+sprint.SPEED_SCALE[roll]*mu[:,roll])
   g[:,roll]=side*.213*np.clip((requested-goal)/.205,-1.45,.7)
  return g
def force(z,o,r,last,change,u):
 score,done=spring(z,o,r,last,change,u)
 speed=o[:,0]
 fast=np.clip((speed-1.3)*.60,0.,1.)
 v=-r[:,4];err=speed-v
 feet=z[:,[4,9],:];contact=feet[:,:,13]
 support=contact.sum(1)
 # A cheap numerical reward for higher heel recovery and net displacement.
 lift=np.maximum(0.,feet[:,:,2]-.1924)
 fold=np.clip((lift-.176)/.264,0.,1.)*np.clip((feet[:,:,1]-z[:,0:1,1]+.05)*4.,0.,1.)
 stride=np.clip((z[:,[3,8],2].max(1)-.74)/.162,0.,1.)
 reach=(1.-contact)*np.clip((.65-lift)*3.,0.,1.)
 steer=np.exp(-11.*np.square(o[:,4])-13.*np.square(o[:,9])-10.*np.square(r[:,3]))
 longstep=np.minimum(.46,np.abs(feet[:,0,1]-feet[:,1,1])-.445)
 compliance=np.maximum(0.,.981-z[:,0,2])
 impulse=np.clip(v-1.,-.58,speed-.85)
 term=2.11*impulse+2.38*np.exp(-1.4*np.square(err))+.64*steer+.37*longstep
 term+=1.98*np.max(fold*reach,1)+1.16*stride+1.40*(support==0)
 term-=.66*np.sum(np.minimum(1.35,np.square(r[:,8:10]))*contact,1)+.59*(support==2)+.71*compliance
 score+=.1*fast*term
 return score.astype('f'),done
class Speed(Track):
 def reset(self,mask):
  super().reset(mask)
  count=mask.sum()
  if count:
   u=min(1.,self.level*1.28)
   self.cap[mask]=self.rng.uniform(3.60+1.02*u,4.94+1.52*u,count)
   self.slope[mask]=self.rng.uniform(1.22,1.85,count)
def validation(actor,stage=1.):
 b=race(actor,n=18,seconds=10.1,pace=np.linspace(4.0,5.99,18),acc=1.42)
 rows=[]
 for i in range(len(b['state'])):
  q=rollout.episode(b,i);m=merit(q)
  m[-1]+=m[0]*(1.82*m[1]+.82*m[2]+.51*min(1.,sprint.assess(q)['flight_share']*3.6))
  rows.append(m)
 return np.mean(rows,0)
if __name__=='__main__':
 register()
 sprint.observe=observe;sprint.freq=freq;sprint.fitness=force
 train.Walk=Speed;train.Agent=Elastic;train.validate=validation
 train.main()
