"""Learn support transfer, starting with bent knees and gradually lower drops.
There are no demonstration actions. The initial bent-knee and fallen configurations
are used only in reset(), never to drive motors or to reposition a moving body.
"""
import stand as base
from stand import *
def observe(z,target):
 o,r=base.observe(z,target)
 # No yaw objective or clock. Mark relative forward/backward lean even at 90 degrees.
 o[:,0]=0.;o[:,1:3]=0.
 for k,i in ((0,0),(1,10)):
  w,x,y,v=z[:,k,3:7].T
  if not i:o[:,0]=2.*(w*x+y*v)
  else:o[:,127]=2.*(w*x+y*v)
 return o,r
def rate_command(last,act,asym=1.):
 if asym<1.:act=.5*(1+asym)*act+.5*(1-asym)*turn(act)
 return np.clip(last+.098*(BASE-last)+RATE*np.clip(act,-1.9,1.9)*1.27,LO,HI)
def judge(z,o,r):
 hip=z[:,0,2];head=r[:,17];com=r[:,:2]
 u=o[:,6];chest=o[:,11];foot=.5*(o[:,98]+o[:,116])
 leg=z[:,[4,9],:3];sole=leg.mean(1);contact=z[:,[4,9],13].sum(1)
 dz=hip-sole[:,2]
 under=np.linalg.norm(sole[:,:2]-com,axis=1)
 # The mean cannot conceal a wide split or a raised leg.
 width=np.linalg.norm(leg[:,1,:2]-leg[:,0,:2],axis=1)
 off=np.maximum(np.linalg.norm(leg[:,:,:2]-com[:,None,:],axis=2)-.145,0).mean(1)
 feet=np.clip(r[:,10:12],0,1.2).mean(1)
 nonboot=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)
 high=np.clip((hip-.58)/.40,0.,1.)
 velocity=np.square(r[:,3:6]).sum(1)
 omega=np.square(o[:,15:21]).sum(1)
 center=np.exp(-10.*under**2-1.8*(width-.28)**2)
 legs=np.clip((dz+.20)*1.12,0,1)
 potential=1.78*hip+1.56*legs-.54*feet-1.46*off+1.18*center+.26*foot
 potential+=.27*head+.37*(head-.32)*center+.64*high*(.6*u+chest)
 active=(hip>.87)&(chest>.78)&(u>.75)&(nonboot==0)&(contact>=1)
 stable=active&(under<.2)&(velocity<.35)&(contact==2)&(np.abs(o[:,15:21]).max(1)<.51)&(hip>.945)&(chest>.91)&(u>.85)
 balance=np.exp(-.78*velocity-.3*omega-3*(1.-u)-4*(1.-chest))
 joints=np.square(o[:,28:49]).mean(1)
 good=.25*active+.47*stable+high*(.22*contact+.65*balance+.28*center-.22*joints)
 effort=.0014*r[:,7]+.0000013*r[:,6]+.014*velocity+.006*np.mean(o[:,49:70]**2,1)
 effort+=high*(.093*omega+.054*np.minimum(2.,r[:,8:10]**2).sum(1))+.024*joints
 return potential,potential+good-np.minimum(1.32,effort),active,stable
def start_pose(rng,n,level,side,kind=None):
 if kind==0:return base.start_pose(rng,n,level,side,0)
 u=level
 def r(a):return rng.uniform(-a,a,n)
 # Vary the difficulty of the initial drop separately from friction, mass and torque.
 c,q,_=base.start_pose(rng,n,u,side,0)
 m=rng.uniform(0,1,n);d=np.minimum(1.,.11+1.65*u)
 difficult=m<(.045+.73*u)
 k=np.where(difficult,0,1)
 back=c[:,3]<0.
 b=rng.uniform(.75,1.65+min(.76,u*3.9),n)
 tip=np.clip(.34*b-.09+r(.085+.13*u),-.08,.83)
 reach=np.maximum(.015,.13*b-.026)+r(.035+.045*u)
 shift=np.clip(rng.uniform(-.5,d,n)*1.19,0,1)
 shift=np.where(m>.88,0.,shift)
 # An independent range of contact starts. Pitch is unconstrained after spawn.
 c[:,3]=np.where(difficult,c[:,3],tip+np.where(back,-1.88,.96)*shift+r(.037))
 c[:,6]=np.where(difficult,c[:,6],-rng.uniform(.001,.018+.035*u,n))
 c[:,10]=np.where(difficult,c[:,10],r(.08+.36*u))
 c[:,4]=np.where(difficult,c[:,4],r(.024+.061*u))
 q[:,0]=np.where(difficult,q[:,0],.019+r(.116)+np.where(back,.6,-.23)*shift)
 for j,s in ((3,-1),(12,1)):
  def setq(a,p):q[:,j+a]=np.where(difficult,q[:,j+a],p)
  setq(0,-(.5*b+reach+tip)*(1.-shift*.62)+r(.04+.08*u))
  setq(1,-s*(.11+r(.05+.037*u)))
  setq(2,r(.039+.048*u))
  setq(3,b*(1.-.45*shift)+r(.049+.067*u))
  setq(4,-(.5*b-reach)*(1.-.54*shift)+r(.051+.079*u))
  setq(5,s*.082+r(.027+.046*u))
  setq(6,-.14+r(.34+.52*u))
  setq(7,-s*(.304+r(.118+.088*u)))
  setq(8,-.58+r(.38))
 return c,np.clip(q,LO,HI),k
class School(base.School):
 def reset(self,mask):
  if not mask.any():return
  n=self.n;u=self.level
  c,q,k=start_pose(self.rng,n,u,self.side)
  self.kind[mask]=k[mask];self.b.reset(c,q,mask);self.ct[mask]=0
  self.limit[mask]=self.rng.integers(64+int(25*u),102+int(34*u),size=int(mask.sum()))
  self.target[mask]=q[mask]
  z=self.b.out[mask];o,r=observe(z,self.target[mask]);self.pot[mask]=judge(z,o,r)[0]
 def observe(self):return observe(self.b.out,self.target)[0]
 def step(self,a):
  p=rate_command(self.target,a,min(1.,.29+1.*self.level))
  z=self.b.advance(p);self.ct+=1
  o,r=observe(z,p);pot,quality,up,stood=judge(z,o,r)
  reward=.023*(quality-2.3)+.33*(pot-self.pot)-.0006*np.mean(a*a,axis=1)
  self.pot=pot;self.target=p
  out=(self.ct>=self.limit)|(r[:,16]>.108)
  test=self.kind==0
  stats=(int(out.sum()),(out&test).sum(),(test&up).sum()/max(test.sum(),1),(test&stood).sum()/max(test.sum(),1),z[test,0,2].mean() if test.any() else 0,
        r[test,17].mean() if test.any() else 0,quality.mean(),r[:,16].max())
  if out.any():
   self.reset(out);o[out]=observe(self.b.out[out],self.target[out])[0]
  return o,reward.astype('f'),out,stats
def validation(actor,side,n=48,level=.45,seconds=5.,seed=135,kind=0,save=None):
 rng=np.random.default_rng(seed);c,q,_=start_pose(rng,n,level,side,kind)
 standing=np.zeros(n);record=[];peak=np.zeros(n);first=np.full(n,999);trace=[]
 with Batch(n,iterations=16,corrections=5,threads=3) as b:
  z=b.reset(c,q)
  for t in range(round(seconds*30)):
   o,r=observe(z,q);a=actor.call(o);q=rate_command(q,a)
   z=b.advance(q);o,r=observe(z,q)
   pot,quality,centered,stood=judge(z,o,r)
   if save:trace.append((z[0].copy(),q[0].copy(),r[0].copy()))
   standing=np.where(stood,standing+1,0)
   peak=np.maximum(peak,standing);first=np.where((standing>=12)&(first==999),t/30.,first)
   record.append([pot.mean(),quality.mean(),z[:,0,2].mean(),r[:,17].mean(),centered.mean(),stood.mean()])
 if save:
  z,a,r=map(np.array,zip(*trace));np.savez_compressed(save,state=z,desired=a,info=r)
 return [*np.mean(record[-45:],0),(peak>=12).mean(),(standing>=12).mean(),np.mean(first[first<999]) if np.any(first<999) else 0]
if __name__=='__main__':
 import rise
 rise.Rise=School;rise.validate=validation;rise.main()
