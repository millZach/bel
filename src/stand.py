"""Closed-loop getting up with a curriculum of increasingly difficult drops.

The only pose selected by this file is the initial state of a physics trial.
The controller itself has no clock. Inputs are feedback, output is a request
to change each of the 21 limited servo setpoints.
"""
from rise import *
from learning import turn
RATE=np.array([.133,.061,.064]+[.235,.093,.072,.236,.141,.078,.3,.141,.21]*2,'f')
def rate_command(last,act,asym=1.):
 if asym<1.:
  act=.5*(1.+asym)*act+.5*(1.-asym)*turn(act)
 # Velocities in servo space. A small leakage prevents setpoint wind-up.
 return np.clip(last+.032*(BASE-last)+RATE*np.clip(act,-1.65,1.65),LO,HI)
def observe(z,target):
 o,r=sense(z,target,0.,0.)
 # A lying robot can be facing the floor, so use its transverse axis as
 # a heading reference. This also works when the chest is horizontal.
 w,x,y,zz=z[:,0,3:7].T
 cx=1.-2.*(y*y+zz*zz);sx=2.*(x*y+w*zz)
 length=np.sqrt(cx*cx+sx*sx+1e-7)
 c=cx/length;s=sx/length
 o[:,0]=0;o[:,1]=0;o[:,2]=0
 for k in (4,7,9,12,15,18,21,23,91,96,99,101,106,109,114,117,119,124):
  ox=o[:,k].copy();oy=o[:,k+1]
  o[:,k]=c*ox+s*oy;o[:,k+1]=c*oy-s*ox
 o[:,1]=.35*s
 o[:,2]=.35*c
 o[:,28:49]*=SCALE/RISE_SCALE
 o[:,70:91]*=SCALE/RISE_SCALE
 o[:,49:70]*=.74
 return o,r
def judge(z,o,r):
 # Only heights, motions, supports and gravitational alignment. No desired
 # sequence of angles. Compare the COM to the boots in horizontal space.
 head=r[:,17];hip=z[:,0,2];feet=r[:,10:12]
 foot_touch=z[:,(4,9),13].sum(1)
 other=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)
 foot_up=.5*(o[:,98]+o[:,116]);uc=o[:,11];uh=o[:,6]
 delta=z[:,[4,9],:2].mean(1)-r[:,:2]
 offset=np.linalg.norm(delta,axis=1)
 angle_from_floor=np.minimum(1.,np.maximum(0.,(uc+.15)/.95))
 hc=np.clip((hip-.17)/.865,0,1);gc=np.clip((head-.16)/1.495,0,1)
 support=np.clip(1.12-offset,0,1)
 centered=(hip>.886)&(uc>.78)&(uh>.74)&(other==0)&(foot_touch>0)
 speed=np.linalg.norm(r[:,3:6],axis=1)
 stable=centered&(offset<.20)&(speed<.62)&(foot_touch==2)&(np.abs(o[:,15:21]).max(1)<.58)&(hip>.94)&(uc>.90)&(uh>.84)
 potential=1.45*hc+1.7*gc+.56*uh+.9*uc+.63*support+.24*foot_up-.28*np.maximum(0.,feet).mean(1)
 potential+=.32*np.minimum(1.,z[:,1,2]+.03)+.43*np.minimum(np.maximum((head-.16)/.51,0),1)
 advanced=np.clip((hc-.59)*3.3,0,1)
 post=np.exp(-.5*np.mean(o[:,28:49]**2,1)-1.3*speed**2-7.*(1.-uc)-5.*(1.-uh))
 good=.40*centered+.41*stable+advanced*(.21*foot_touch+.61*post+.26*o[:,2]+.38*support)
 effort=.0014*r[:,7]+.0000014*r[:,6]+.014*speed**2+.007*np.mean(o[:,49:70]**2,1)
 # Pay attention to quiet, neutral posture only once a foot-supported stance is reachable.
 effort+=advanced*(.092*np.sum(o[:,15:21]**2,axis=1)+.18*np.mean(o[:,28:49]**2,axis=1)+.055*np.minimum(1.,r[:,8:10]**2).sum(1))
 quality=potential+good-np.minimum(effort,1.45)
 return potential,quality,centered,stable
def start_pose(rng,n,level,side,kind=None):
 # Independent random starts covering falls, bent legs and folded stances.
 # No trajectory is specified past the start. A drop puts the hull under gravity.
 u=level
 def noise(a):return rng.uniform(-a,a,n)
 if kind is None:
  k=rng.choice(4,size=n,p=[.22+.52*u,.29-.18*u,.32-.22*u,.17-.12*u])
 else:k=np.full(n,kind)
 direction=np.where(rng.random(n)>.5,1,-1)if side=='either' else np.full(n,1 if side=='prone'else -1)
 prone=direction==1
 c=config(n,friction=.926+noise(.039+.131*u),strength=1.+noise(.02+.06*u),weight=1.+noise(.01+.044*u),
  height=-rng.uniform(.005,.07+.115*u,n),yaw=noise(.03+.22*u),roll=noise(.033+.165*u),
  wx=noise(.19+.67*u),wy=noise(.11+.42*u))
 q=rest(n);bend=rng.uniform(.82,2.38,n);tip=rng.uniform(.025,.47,n)
 fold=rng.uniform(.60,1.32,n)
 c[:,3]=np.select([k==0,k==1,k==2],[direction*(1.555+noise(.09+.29*u)),direction*(1.24+noise(.29)),np.where(prone,fold,-fold*.54)],tip)
 q[:,0]=np.select([k==1,k==2,k==3],[noise(.22),np.where(prone,noise(.19),.59+noise(.23)),.12+noise(.22)],noise(.045))
 for idx,s in ((3,-1),(12,1)):
  q[:,idx]=np.select([k==1,k==2,k==3],[-.63+noise(.41),-1.67+noise(.39),-.58*bend-tip],-.19+noise(.13+.18*u))
  q[:,idx+1]=-s*(.115+noise(.075+.105*u))
  q[:,idx+2]=noise(.08+.067*u)
  q[:,idx+3]=np.select([k==1,k==2,k==3],[1.26+noise(.81),1.98+noise(.39),bend],.38+noise(.22+.13*u))
  q[:,idx+4]=np.select([k==2,k==3],[-.36+noise(.43),-.39*bend],-.2+noise(.12+.14*u))
  q[:,idx+5]=s*.066+noise(.046+.066*u)
  q[:,idx+6]=np.select([k==1,k==2,k==3],[-.96+noise(.62),-.61+noise(.52),-.34+noise(.62)],-.18+noise(.52))
  q[:,idx+7]=-s*(.35+noise(.12+.16*u));q[:,idx+8]=-.56+noise(.35)
 return c,np.clip(q,LO,HI),k
class School:
 def __init__(self,n,seed,threads,side,level):
  self.n=n;self.b=Batch(n,threads=threads,iterations=16,corrections=5)
  self.rng=np.random.default_rng(seed);self.side=side;self.ct=np.zeros(n,np.int32)
  self.kind=self.ct.copy();self.target=rest(n);self.level=level
  self.pot=np.zeros(n,'f');self.limit=self.ct.copy();self.reset(np.ones(n,bool))
 def reset(self,mask):
  if not mask.any():return
  n=self.n;u=self.level
  c,q,k=start_pose(self.rng,n,u,self.side)
  self.kind[mask]=k[mask];self.b.reset(c,q,mask);self.ct[mask]=0
  self.limit[mask]=self.rng.integers(76+int(21*u),128+int(33*u),size=int(mask.sum()))
  self.target[mask]=q[mask]
  z=self.b.out[mask];o,r=observe(z,self.target[mask]);self.pot[mask]=judge(z,o,r)[0]
 def observe(self):return observe(self.b.out,self.target)[0]
 def step(self,a):
  p=rate_command(self.target,a,min(1.,.39+1.3*self.level))
  z=self.b.advance(p);self.ct+=1
  obs,r=observe(z,p);pot,quality,centered,stood=judge(z,obs,r)
  reward=.032*(quality-2.)+.36*(pot-self.pot)-.00065*np.mean(a*a,axis=1)
  self.pot=pot;self.target=p
  out=(self.ct>=self.limit)|(r[:,16]>.105)
  test=self.kind==0
  stats=(int(out.sum()),(out&test).sum(),(test&centered).sum()/max(test.sum(),1),(test&stood).sum()/max(test.sum(),1),z[test,0,2].mean() if test.any() else 0,
        r[test,17].mean() if test.any() else 0,quality.mean(),r[:,16].max())
  if out.any():
   self.reset(out);obs[out]=observe(self.b.out[out],self.target[out])[0]
  return obs,reward.astype('f'),out,stats
def validation(actor,side,n=48,level=.45,seconds=5.,seed=135,kind=0,save=None):
 rng=np.random.default_rng(seed)
 c,q,_=start_pose(rng,n,level,side,kind)
 standing=np.zeros(n);record=[];peak=np.zeros(n);first=np.full(n,999);trace=[]
 with Batch(n,iterations=16,corrections=5,threads=4) as b:
  z=b.reset(c,q)
  for t in range(round(seconds*30)):
   o,r=observe(z,q);a=actor.call(o);q=rate_command(q,a)
   z=b.advance(q);o,r=observe(z,q)
   pot,quality,centered,stood=judge(z,o,r)
   if save:trace.append((z[0].copy(),q[0].copy(),r[0].copy()))
   standing=np.where(stood,standing+1,0)
   peak=np.maximum(peak,standing);first=np.where((standing>=12)&(first==999),t/30.,first)
   record.append([pot.mean(),quality.mean(),np.mean(z[:,0,2]),r[:,17].mean(),centered.mean(),stood.mean()])
 if save:
  z,a,r=map(np.array,zip(*trace));np.savez_compressed(save,state=z,desired=a,info=r)
 stats=np.mean(record[-45:],0)
 return [*stats,(peak>=12).mean(),(standing>=12).mean(),np.mean(first[first<999]) if np.any(first<999) else 0]
if __name__=='__main__':
 import rise
 rise.Rise=School;rise.validate=validation;rise.main()
