"""Second phase of running. Reward torso balance, bent arms for faster
counter-swing and less sideways drift. The joint trajectories remain free.
"""
import sprint
from sprint import *
original=sprint.fitness
def athletic(z,o,r,last,change,u):
 score,done=original(z,o,r,last,change,u)
 speed=o[:,0]
 run=np.clip((speed-.84)*1.35,.10,1.)
 q=BASE+o[:,28:49]*SCALE
 bend=-q[:,[11,20]]
 angular=(q[:,9]-q[:,18])
 gap=z[:,9,1]-z[:,4,1]
 front=o[:,107]-o[:,125]
 # Encourage compact elbows and opposing momentum instead of locking the
 # arms. No shoulder or elbow keyframes are supplied to the policy.
 elbow=np.exp(-2.24*np.square(bend-1.19)).mean(1)
 shoulder=np.exp(-2.3*np.square(angular-1.35*gap))
 hands=np.exp(-1.5*np.square(front-1.48*gap))
 high=np.exp(-8.*np.square((q[:,10]-q[:,19])*.5-.32))
 trunk=np.exp(-31.*np.square(o[:,10]+.055*speed)-6.*np.square(o[:,9]))
 hips=np.exp(-22.*np.square(z[:,0,2]-.985))
 tilt=np.exp(-11.*np.square(o[:,4]) - 18.*np.square(o[:,9]))
 posture=.62*elbow+.30*shoulder+.26*hands+.070*high+.68*trunk+.13*hips+.14*tilt
 forward=-r[:,4];vx=r[:,3];steady=np.exp(-1.83*(speed-forward)**2-4.3*vx*vx)
 jerk=np.square(change/SPEED_SCALE).mean(1)
 stride=np.abs(z[:,4,1]-z[:,9,1]);air=z[:,[4,9],13].sum(1)<.5
 hover=air*np.clip(r[:,10:12].min(1)/.027,0.,1.)
 loss=.075*jerk+.12*np.minimum(1.,abs(z[:,0,0]))+.12*(vx**2)
 score+=(run*(posture+.23*hover+.55*steady)-loss)*.10
 return score,done
class Athletic(School):
 def reset(self,mask):
  super().reset(mask)
  m=mask.sum()
  if m:
   u=np.minimum(1.,self.level*1.4)
   self.cap[mask]=self.rng.uniform(1.92+.25*u,2.42+.63*u,m)
   self.slope[mask]=self.rng.uniform(.69,1.25,m)
def quality(q):
 angle=q['state'][:,1,3:7];w,x,y,z=angle.T
 pitch=np.rad2deg(np.arcsin(np.clip(2.*(w*x-y*z),-1.,1.)))
 o,_=sense(q['state'],q['desired'],0.,0.)
 rot=np.degrees(o[:,28:49]*SCALE+BASE)
 p=slice(96,None)
 bend=-rot[p][:,[11,20]]
 ratio=np.corrcoef((o[p,107]-o[p,125]),q['state'][p,9,1]-q['state'][p,4,1])[0,1]
 return dict(forward_lean_deg=float(pitch[p].mean()),elbow_bend_deg=float(bend.mean()),elbow_std_deg=float(bend.std()),
   shoulder_range_deg=float(np.ptp(rot[p,9])),arm_leg_correlation=float(ratio))
def validation(actor,stage=1.):
 b=race(actor,n=18,seconds=7.8,pace=np.linspace(2.08,2.86,18))
 rows=[]
 for i in range(len(b['state'])):
  r=episode(b,i);m=assess(r);q=quality(r)
  form=np.exp(-((q['forward_lean_deg']-8.)/8.2)**2-((q['elbow_bend_deg']-68.)/27.)**2)
  reward=m['score']+.63*form+.84*m['success']
  rows.append([m['upright'],m['speed'],m['success'],q['elbow_bend_deg'],q['forward_lean_deg'],m['flight_share'],reward])
 return np.mean(rows,axis=0)
if __name__=='__main__':
 sprint.fitness=athletic;train.Walk=Athletic;train.validate=validation
 train.valid_columns='upright speed passed elbow_bend forward_lean flight_share score'
 train.rating=lambda r:r[-1]+.47*r[0]+.52*r[2]
 train.main()
