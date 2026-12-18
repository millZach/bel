"""Build speed from a learned running actor. Standard motor limits, one
placement, unactuated pelvis. The clock sets step frequency and never poses
a limb. A pass requires separate left and right landings with true flight.
"""
import os,numpy as np
import sprint,tempo,train,rollout
from env import *
from course import evaluate
from learning import load

def freq(speed):
 # One cycle per left/right pair. Avoid driving frequency above 2 Hz too early.
 return np.minimum(2.18,.685+.382*np.minimum(speed,2.12)+.232*np.maximum(0.,speed-2.12))
def observe(z,target,v,phase,*other):
 o,r=sense(z,target,v,phase)
 return o,r

def reward(z,o,r,last,change,u):
 score,done=tempo.athletic(z,o,r,last,change,u)
 speed=o[:,0];fast=np.clip((speed-1.11)/1.2,.065,1.)
 v=-r[:,4];err=speed-v
 match=np.exp(-1.65*err**2-2.2*r[:,3]**2)
 push=np.clip(v-.8,-.45,speed-.74)
 p=np.abs(o[:,1])
 aerial=np.clip((.69-p)*2.9,0.,1.)
 support=z[:,[4,9],13].sum(1)
 sole=np.maximum(0.,r[:,10:12].min(1))
 # Do not give full credit merely for sliding at high speed. The two
 # physical boot contacts must repeatedly release and reestablish.
 air=(support==0)*(.47+.53*np.minimum(1.,sole/.033))
 load=np.clip((p-.65)*3.,0.,1.)*(support==1)
 offset=z[:,9,1]-z[:,4,1]
 goal=np.minimum(.995,.484*speed/freq(speed))
 coordination=np.exp(-4.75*np.square(offset+goal*o[:,2]))
 glide=np.clip(air*(1.19+2.6*aerial)+.78*load,0.,3.81)
 motion=.69*coordination+2.04*match+1.09*push+glide
 # Penalize lateral lean, skating and two-foot braking.
 slip=np.sum(np.minimum(1.8,np.square(r[:,8:10]))*z[:,[4,9],13],1)
 elbows=(BASE+o[:,28:49]*SCALE)[:,[11,20]]
 arms=np.exp(-3.*np.square(elbows+1.19)).mean(1)
 upright=np.exp(-28.*np.square(o[:,10]+.057*speed)-28.*np.square(o[:,9]))
 cost=.34*slip+.49*(support==2)+.58*np.maximum(0.,np.abs(r[:,3])-.21)**2
 cost+=.23*np.maximum(0.,np.abs(z[:,0,0])-.28)**2+.26*np.minimum(1.8,np.abs(err))
 # Improve temporal credit for elbow flexion. Penalize a straight
 # commanded elbow as well as a straight measured one.
 flex=(last+change)[:,[11,20]]
 armgoal=np.exp(-1.24*np.square(flex+1.18)).mean(1)
 target_pitch=(last+change)[:,9]-(last+change)[:,18]
 swing=np.exp(-.9*np.square(target_pitch-1.49*offset))
 score+=.10*fast*(motion+.92*armgoal+.70*arms+.42*swing+.45*upright-np.minimum(cost,2.4))
 return score,done

class School(sprint.School):
 def reset(self,mask):
  super().reset(mask)
  count=mask.sum()
  if count:
   u=np.minimum(1.,self.level*1.37)
   self.cap[mask]=self.rng.uniform(2.26+.57*u,2.95+1.33*u,count)
   self.slope[mask]=self.rng.uniform(.90,1.56,count)
   self.time[mask]=self.rng.integers(2,13,count)

def race(model,n=18,seed=2065,pace=3.4,seconds=10.,threads=4,variation=1.,acc=1.18,freqfn=freq,servo=sprint.cmd):
 c,s,p=rollout.conditions(n,seed,variation=variation)
 v=np.minimum(np.broadcast_to(pace,(n,)),.61+np.maximum(0.,np.arange(round(seconds*30))/30.-.38)[:,None]*acc).astype('f')
 return evaluate(model,c,v,np.zeros_like(v),p,threads,False,servo,observe,freqfn)

def validation(actor,stage=1.):
 b=race(actor,n=18,seconds=8.6,pace=np.linspace(2.65,4.02,18))
 rows=[]
 for i in range(len(b['state'])):
  r=rollout.episode(b,i);m=sprint.assess(r);q=tempo.quality(r)
  speed=float(-r['info'][-123:,4].mean())
  form=np.exp(-((q['forward_lean_deg']-10.)/8.2)**2-((q['elbow_bend_deg']-68.)/28.)**2)
  reward=m['upright']*(.60*m['score']+.37*form+1.38*m['success']+1.53*speed-.35*min(1.,m['lateral']))
  rows.append([m['upright'],speed,m['success'],q['elbow_bend_deg'],q['forward_lean_deg'],m['flight_share'],reward])
 return np.mean(rows,axis=0)

if __name__=='__main__':
 sprint.observe=observe;sprint.freq=freq;sprint.fitness=reward
 train.Walk=School;train.validate=validation
 train.valid_columns='upright speed passed elbow_bend forward_lean flight_share score'
 train.rating=lambda r:r[-1]+.70*r[0]+.29*r[2]
 train.main()
