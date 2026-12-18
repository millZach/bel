"""Transfer a bent-arm run into a faster, more elastic stride.

The training reward measures lift, momentum, hand travel and actual flight
at the ground sensors. The deployed controller is still the same dense
actor, phase input, torque caps and servo rate as the baseline sprint.
"""
import stride
from stride import *
class Drive(Agent):
 def regularize(self,x,mu):
  h=BASE+x[:,28:49]*SCALE
  vel=x[:,49:70]/.22
  pace=np.clip((x[:,0]-.70)*.53,0.,1.)
  fast=.08+.92*pace
  rel=(h[:,12]-h[:,3])+.079*(vel[:,12]-vel[:,3])
  drive=np.tanh(1.52*rel)
  g=np.zeros_like(mu)
  for j,k in ((3,1.),(12,-1.)):
   ext=k*drive
   shoulder=.18+(.51+.69*fast)*ext
   elbow=-.61-fast*(.84-.317*ext)
   outward=k*(.242+.079*pace+.055*np.maximum(0.,-ext))
   for col,target,gain,tolerance in ((j+6,shoulder,.235,.086),(j+7,outward,.081,.11),(j+8,elbow,.187,.115)):
    err=BASE[col]+sprint.SPEED_SCALE[col]*mu[:,col]-target
    e=err-np.clip(err,-tolerance,tolerance)
    g[:,col]=gain*(.175+.825*fast)*np.clip(e/sprint.SPEED_SCALE[col],-1.45,1.45)
  return g

def spring(z,o,r,last,change,u):
 score,done=sprint_form(z,o,r,last,change,u)
 speed=o[:,0]
 run=np.clip((speed-.88)*.82,.0,1.)
 boot=z[:,[4,9],13]
 support=boot.sum(1)
 feet=z[:,[4,9],2]
 clear=np.maximum(0.,r[:,10:12].min(1))
 air=(support==0)*(.53+.47*np.minimum(1.,clear/.028))
 # Credit an actual transfer of vertical momentum into an airborne step.
 # A reward for flight also without a phase gate makes takeoff learnable
 # even if contact changes fall between the nominal clock crossings.
 lift=np.clip(r[:,5]/.77,0.,1.)
 rear=z[:,[4,9],1]-z[:,0:1,1]
 behind=np.clip((rear-.06)*5.,0.,1.)
 push=(boot*behind).max(1)*lift
 heel=np.clip((feet-.322)/.26,0.,1.)
 tuck=np.sum((1.-boot)*heel*behind,1)
 # Arms should drive up toward the rib cage and clear the hips behind.
 high=np.clip((r[:,12:14].max(1)-z[:,0,2]-.06)/.34,0.,1.)
 travel=np.clip(np.abs(o[:,107]-o[:,125])/1.37,0.,1.)
 knees=np.clip((z[:,[3,8],2].max(1)-.715)/.165,0.,1.)
 pace=np.clip(-r[:,4]-.76,-.4,speed-.64)
 tip=np.max(np.abs(o[:,49:70]),axis=1)
 charge=1.38*pace+1.62*np.exp(-1.45*np.square(speed+r[:,4]))
 charge+=2.95*air+1.63*push+.62*lift+.61*high+.39*travel+.78*tuck+.43*knees
 cost=.26*np.maximum(0.,tip-4.)**2+.38*(support==2)+.57*np.maximum(0.,np.abs(r[:,5])-1.12)**2
 cost+=.48*np.maximum(0.,.94-z[:,0,2])+.55*np.maximum(0.,np.abs(z[:,0,0])-.22)**2
 score+=.1*run*(charge-np.minimum(cost,2.4))
 return score.astype('f'),done
class Track(Athlete):
 def reset(self,mask):
  super().reset(mask)
  count=mask.sum()
  if count:
   u=min(1.,self.level*1.45)
   self.cap[mask]=self.rng.uniform(3.03+.56*u,4.06+1.08*u,count)
   self.slope[mask]=self.rng.uniform(1.04,1.65,count)
   self.time[mask]=self.rng.integers(2,9,count)
def validation(actor,stage=1.):
 b=race(actor,n=18,seconds=9.,pace=np.linspace(3.35,4.85,18),acc=1.28)
 rows=[]
 for i in range(len(b['state'])):
  q=rollout.episode(b,i);m=merit(q)
  m[-1]+=m[0]*(1.11*m[1]+.78*m[2]+.51*min(1.,sprint.assess(q)['flight_share']*3.6))
  rows.append(m)
 return np.mean(rows,0)
if __name__=='__main__':
 register()
 sprint.fitness=spring
 train.Walk=Track;train.Agent=Drive;train.validate=validation
 train.main()
