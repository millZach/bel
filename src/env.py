"""Goal-based locomotion. The clock gives timing and alternates sides.
No position, joint trajectory or contact is imposed on the robot."""
from body import *
lib.read_sensors.argtypes=[C.c_int]+[ptr]*6
lib.read_sensors.restype=None
BASE=rest(1)[0]
SCALE=np.array([.24,.14,.23]+[.45,.185,.125,.55,.32,.145,.43,.185,.36]*2,np.float32)
MOTOR_MIRROR=np.r_[0:3,12:21,3:12]
MOTOR_SIGN=np.array([1,-1,-1]+[1,-1,-1,1,1,-1,1,-1,1]*2,np.float32)
OBS_MIRROR=np.r_[0:28,MOTOR_MIRROR+28,MOTOR_MIRROR+49,MOTOR_MIRROR+70,109:127,91:109,127]
OBS_SIGN=np.ones(128,np.float32)
OBS_SIGN[[1,2,4,7,9,12,16,17,19,20,21,23]]=-1
OBS_SIGN[28:91]=np.tile(MOTOR_SIGN,3)
for i in (91,109):OBS_SIGN[[i,i+5,i+8,i+10,i+15]]=-1
def sense(z,target,speed,phase):
 z=np.ascontiguousarray(z,dtype=np.float32)
 target=np.ascontiguousarray(target,dtype=np.float32)
 n=len(z)
 assert z.shape==(n,12,24) and target.shape==(n,21)
 obs=np.empty((n,128),np.float32);r=np.empty((n,20),np.float32)
 lib.read_sensors(n,*[a.ctypes.data for a in (z,target,BASE,SCALE,obs,r)])
 obs[:,0]=speed;obs[:,1]=np.sin(phase);obs[:,2]=np.cos(phase)
 np.clip(obs,-5,5,out=obs)
 return obs,r
def reward_walk(z,obs,r,prev,change,strict=1.0):
 speed=obs[:,0]
 vx,forward,vz=r[:,3],-r[:,4],r[:,5]
 zhip=z[:,0,2]
 vxerr=vx**2
 tracking=np.exp(-3.6*(forward-speed)**2-4.8*vxerr)
 # Upright torso, stable gaze and root. The foot must actually swing, support and clear the ground.
 lean=(1-obs[:,6])+.72*(1-obs[:,11])
 heading=.5*(obs[:,8]+obs[:,22])
 upright=np.exp(-9*lean-3.8*(heading+1)-25*(zhip-1.045)**2)
 height=np.maximum(r[:,10:12],0.)
 contacts=z[:,(4,9),13]
 ph=obs[:,1:2]*np.array([1,-1],np.float32)
 swing=np.clip((ph-.06)*1.9,0,1)
 stance=np.clip((.28-ph)*2,0,1)
 loaded=np.sum(contacts*stance,axis=1)/np.maximum(1,stance.sum(1))
 clearance=np.sum(np.minimum(height/.054,1)*swing,axis=1)
 plant=np.sum(np.minimum(height/.025,1)*stance,axis=1)
 slip=np.sum(contacts*np.minimum(r[:,8:10]**2,2.),axis=1)
 scuff=(np.maximum(0,height-.127)**2).sum(1)
 # Encourage a real stride and opposing arm swing, without prescribing a body pose sequence.
 stride=z[:,9,1]-z[:,4,1]
 fore=obs[:,107]-obs[:,125]
 step_ok=np.exp(-5*(stride+.44*speed*obs[:,2])**2)
 arm_ok=np.exp(-2.0*(fore-1.12*stride)**2)
 width=z[:,9,0]-z[:,4,0]
 alignment=np.exp(-20*(width-.253)**2)
 feet=obs[:,98]+obs[:,116]
 balance=(np.square(obs[:,15:21])).mean(1)
 angles=obs[:,28:49]
 joint_vel=np.mean(np.square(obs[:,49:70]),axis=1)
 bend=np.maximum(angles[:,[6,15]]-1.55,0).sum(1)
 act=np.mean(np.square(change/SCALE),axis=1)
 drift=(np.maximum(0,abs(z[:,0,0])-.2)**2)
 penalty=.31*slip+1.55*scuff+.23*vz*vz+.47*balance+.15*joint_vel+.32*act+.042*r[:,7]+.00005*r[:,6]
 penalty+=.22*drift+.18*bend+.043*np.mean(angles**2,1)+.085*(2-feet)
 bad=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 done=(zhip<.74)|(obs[:,6]<.60)|(obs[:,11]<.55)|(heading>-.34)|bad|(r[:,16]>.048)
 raw=.35+1.65*tracking+.64*upright+.23*loaded+.74*clearance-.21*plant+.46*step_ok+.12*alignment+.12*arm_ok
 raw+=.36*np.clip(forward,-.5,speed+.09)
 reward=.1*(raw-np.minimum(3.,penalty*(.58+.42*strict)))-done*.65
 return reward.astype('f'),done
def command(last,act):
 return last+.4*(np.clip(BASE+SCALE*np.clip(act,-2.5,2.5),LO,HI)-last)
class Walk:
 def __init__(self,n,seed=30,threads=6,horizon=180):
  self.b=Batch(n,threads=threads,iterations=16,corrections=5)
  self.n=n;self.rng=np.random.default_rng(seed)
  self.phase=np.zeros(n,np.float32);self.speed=np.ones(n,np.float32);self.freq=self.speed.copy()
  self.ct=np.zeros(n,np.int32);self.limit=self.ct.copy();self.target=rest(n)
  self.horizon=horizon;self.level=0.;self.count=0;self.faults=0
  self.reset(np.ones(n,bool))
 def reset(self,dead):
  m=dead.sum()
  if not m:return
  u=self.level; rng=self.rng.uniform
  self.phase[dead]=rng(0,2*np.pi,m)
  self.speed[dead]=rng(.51-.045*u,.68+.24*u,m)
  self.freq[dead]=(.69+.27*self.speed[dead]+rng(-.035,.035,m))
  self.ct[dead]=0;self.limit[dead]=self.rng.integers(int(.66*self.horizon),self.horizon+1,m)
  n=self.n;r=.012+.017*u
  c=config(n,friction=rng(.87-.15*u,1.01+.06*u,n),strength=rng(.99-.06*u,1.02+.04*u,n),
   weight=rng(.99-.045*u,1.01+.045*u,n),pitch=rng(-r,r,n),roll=rng(-r,r,n),
   yaw=rng(-r,r,n),vx=rng(-.02-.08*u,.02+.08*u,n),vy=rng(-.14,-.015,n))
  self.target[dead]=BASE
  self.b.reset(c,self.target,dead)
 def observe(self):return sense(self.b.out,self.target,self.speed,self.phase)[0]
 def step(self,act):
  before=self.target;goal=command(before,act)
  pushes=None
  if self.level>.15:
   pushed=(self.ct>21)&(self.rng.random(self.n)<.012)
   if pushed.any():
    pushes=np.zeros((self.n,3),'f')
    pushes[pushed,:2]=self.rng.uniform(-18,18,(pushed.sum(),2))*self.level
  z=self.b.advance(goal,pushes)
  self.target=goal
  self.ct+=1;self.phase+=self.freq*(2*np.pi/30.)
  obs,r=sense(z,self.target,self.speed,self.phase)
  reward,failed=reward_walk(z,obs,r,before,self.target-before,self.level)
  ended=failed|(self.ct>=self.limit)
  numbers=(int(ended.sum()),int(failed.sum()),self.ct[ended].sum(),-z[ended,0,1].sum(),
           -r[:,4].mean(),r[:,10:12].max(1).mean(),z[:,(4,9),13].sum(1).mean(),z[:,0,2].mean())
  if ended.any():
   self.reset(ended);obs[ended]=sense(self.b.out[ended],self.target[ended],self.speed[ended],self.phase[ended])[0]
  return obs,reward,ended,numbers
