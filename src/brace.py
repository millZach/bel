"""Train within conservative hip extension and spine limits. No prescribed sequence.
The same feedback policy is shown both prone and supine drops as well as bent-knee starts.
"""
import center
from center import *
base_start=center.start_pose
base_rate=center.rate_command
base_judge=center.judge
L=LO.copy();H=HI.copy()
# A bent knee plus extreme hip hyperextension could let the previous policy
# fold its heels against its back. Limit backward travel in this experiment.
L[0]=-.24;H[[3,12]]=.08;L[[4,13]]=-.61;H[[4,13]]=.61
L[[6,15]]=.035;H[[6,15]]=2.40
def rate_command(last,act,asym=1.):
 p=base_rate(last,act,asym)
 return np.clip(p,L,H)
def start_pose(rng,n,level,side,kind=None):
 # Keep using difficult starts in early updates to prevent forgetting floor contact.
 c,q,k=base_start(rng,n,min(1.,level+.072),side,kind)
 if kind is None:
  prone=c[:,3]>0
  close=rng.random(n)<.37
  folded=rng.random(n)<.48
  # At drop, vary the hip flexion and independent initial knee flexion.
  # Only the initial configuration changes. All later motion is solved.
  for j,s in ((3,-1),(12,1)):
   use=(k==0)&~close&folded
   q[use,j]=rng.uniform(-1.47,-.47,use.sum())
   q[use,j+3]=rng.uniform(.84,2.26,use.sum())
  steady=close&(k==0);count=steady.sum()
  q[steady]=rest(count)+rng.standard_normal((count,21),dtype='f')*(.025+.06*level)*SCALE
  c[steady,3]=np.sign(c[steady,3])*rng.uniform(1.49,1.62,count)
  c[steady,4]=rng.uniform(-.038,.038,count);c[steady,6]=-rng.uniform(.001,.017,count)
  c[steady,10:12]*=.21
 return c,np.clip(q,L,H),k
def judge(z,o,r):
 pot,good,ready,stable=base_judge(z,o,r)
 hip=z[:,0,2];head=r[:,17];uc=o[:,11]
 feet=z[:,[4,9],13].sum(1);hands=z[:,[6,11],13].sum(1)
 to_floor=z[:,1,13];chest=z[:,1,2]
 side=np.linalg.norm(z[:,[4,9],:2]-z[:,0:1,:2],axis=2).mean(1)
 # Supporting the center of mass between hands and feet can earn credit
 # before the trunk is fully upright. A headstand is particularly costly.
 above=np.clip(chest-.21,0,.54)
 rising=np.clip((hip-.45)/.44,0,1)
 lifted=np.clip(head-.165,0.,.54)
 penalty=2.37*np.maximum(-uc,0)+1.62*np.maximum(hip-head,0)+1.20*np.clip((.259-head)/.127,0,1)*hip
 delta=.82*hip+.68*above+.84*lifted-.69*side-penalty
 pot+=delta
 good+=delta-.28*to_floor+.14*feet+(.65*hip+.19*above)*hands*(1-rising)
 good-=.039*np.square(o[:,15:21]).sum(1)+.024*np.square(r[:,3:6]).sum(1)
 return pot,good,ready,stable
if __name__=='__main__':
 import rise
 center.start_pose=start_pose;center.judge=judge;center.rate_command=rate_command
 rise.Rise=School;rise.validate=validation;rise.main()
