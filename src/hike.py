"""Feedback control on physical slopes and blocks. The terrain probes are
ideal height measurements at the pelvis, each foot, and six places ahead.
"""
import sys,os
import terrain,train,rollout
from env import *
from course import evaluate
from learning import load
def cadence(v):return .69+.27*v
def probe(z,target,v,ph,heading=None,turn=None,acc=None,heights=None):
 o,r=sense(z,target,v,ph)
 assert heights is not None
 base=heights[:,0]
 under=heights[:,1:3]
 o[:,3]-=3.*base;o[:,27]-=base
 for k,idx in enumerate((91,109)):
  o[:,idx+2:idx+4]=np.minimum(3.,(z[:,4+5*k,14:16]-under[:,k,None])*12.)
  r[:,10+k]-=under[:,k]
 ahead=heights[:,3:]-base[:,None]
 # The old body-contact indicators 25 and 26 were identically zero on
 # nonterminal observations. Reuse their slots to preserve the architecture.
 o[:,25]=np.clip(11.*ahead[:,0],-1.4,1.4)
 o[:,26]=np.clip(11.*np.max(ahead[:,1:4],1),-1.4,1.4)
 o[:,127]=np.clip(9.*(ahead[:,4]+ahead[:,5])*.5,-1.4,1.4)
 o[:,27]+=.65*np.clip(10.*ahead.min(1),-1.,1.)
 return np.clip(o,-5.,5.),r
def scoring(z,o,r,heights,last,p,level):
 a=z.copy();a[:,0,2]-=heights[:,0]
 raw,fail=reward_walk(a,o,r,last,p-last,level)
 swing=np.clip((o[:,1:3][:,:1]*np.array([1.,-1.],'f')-.10)*2.4,0.,1.)
 obstacle=np.maximum(0.,np.max(heights[:,3:7],1)-heights[:,0])
 needed=.096+np.clip(obstacle,0.,.085)
 high=np.clip(r[:,10:12]/needed[:,None],0.,1.)
 clearance=(high*swing).sum(1)
 crossing=np.exp(-4.*(o[:,0]+r[:,4])**2-3.*r[:,3]**2)
 lift=np.clip(-r[:,4],-.25,.89)
 scuff=np.sum(np.minimum(.6,np.maximum(0.,r[:,10:12]-.229))**2,1)
 reward=raw+.050*clearance+.024*crossing+.033*lift-.081*scuff
 return reward.astype('f'),fail
class Trail:
 def __init__(self,n,seed,threads,horizon):
  assert HULL=='course'
  self.n=n;self.b=Batch(n,threads,16,5);self.rng=np.random.default_rng(seed);self.L=horizon
  self.rng_ground=np.random.default_rng(seed+78)
  self.speed=np.zeros(n,'f');self.phase=self.speed.copy()
  self.target=rest(n);self.ct=np.zeros(n,'i');self.limit=self.ct.copy();self.level=0.
  self.profiles=np.empty((n,32,4),'f');self.reader=terrain.Scan(self.profiles)
  self.reset(np.ones(n,bool))
 def reset(self,mask):
  m=mask.sum()
  if not m:return
  n=self.n;u=self.level;g=self.rng
  def r(v):return g.uniform(-v,v,n)
  c=config(n,friction=.93+r(.064+.108*u),strength=1.+r(.029+.045*u),weight=1.+r(.021+.034*u),
      pitch=r(.016+.006*u),roll=r(.017+.009*u),yaw=r(.024+.013*u),vx=r(.05),vy=-g.uniform(.006,.070,n))
  lvl=np.minimum(1.18,.22+u*1.32)
  self.profiles[mask]=terrain.generate(m,self.rng_ground,difficulty=g.uniform(.45*lvl,lvl,m))
  self.b.terrain(self.profiles,mask)
  self.speed[mask]=g.uniform(.528,.71,m);self.phase[mask]=g.uniform(-np.pi,np.pi,m)
  self.target[mask]=BASE;self.ct[mask]=0;self.limit[mask]=g.integers(int(.71*self.L),self.L+1,m)
  self.b.reset(c,self.target,mask)
 def observe(self):
  z=self.b.out;return probe(z,self.target,self.speed,self.phase,heights=self.reader(z))[0]
 def step(self,a):
  last=self.target;p=command(last,a)
  z=self.b.advance(p)
  self.ct+=1;self.target=p;self.phase+=np.float32(2*np.pi/30)*cadence(self.speed)
  heights=self.reader(z);o,r=probe(z,p,self.speed,self.phase,heights=heights)
  score,fail=scoring(z,o,r,heights,last,p,self.level)
  end=fail|(self.ct>=self.limit)
  stats=(end.sum(),fail.sum(),self.ct[end].sum(),-z[end,0,1].sum(),-r[:,4].mean(),r[:,10:12].max(1).mean(),
    z[:,[4,9],13].sum(1).mean(),z[:,0,2].mean())
  if end.any():
   self.reset(end);o[end]=self.observe()[end]
  return o,score,end,stats
def run(policy,name='mixed',n=32,seed=6359,difficulty=1.,seconds=15.,speed=.63,threads=4,feedback=True):
 c,s,p=rollout.conditions(n,seed,speed,variation=.82)
 g=np.random.default_rng(seed+89)
 if type(name)==str:ground=terrain.generate(n,g,name,difficulty)
 else:ground=np.array([terrain.generate(1,g,k,difficulty)[0]for k in name])
 v=np.broadcast_to(s[None],(round(seconds*30),n)).copy()
 def simple(z,target,v,ph,*other):return sense(z,target,v,ph)
 return evaluate(policy,c,v,np.zeros_like(v),p,threads,False,command,probe if feedback else simple,cadence,heights_fn=terrain.Scan(ground),terrain=ground)
def report(r):
 z=r['state'];floor=r['terrain'];q=z[:,0,:3];x=-q[:,1]
 endpoints=np.flatnonzero(floor[:,1]<59.99);last=floor[endpoints[-1],1]
 exceeded=x[-1]-last
 bumper=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 profile=np.broadcast_to(floor,(len(z),32,4))
 at=terrain.sample(profile,np.stack((x,-z[:,4,1],-z[:,9,1]),axis=1))
 ht=q[:,2]-at[:,0]
 ok=(ht>.78)&(up(z[:,0])>.7)&(up(z[:,1])>.66)&(~bumper)
 standing=bool(ok.all())
 loss=int(np.flatnonzero(~ok)[0])if not standing else len(ok)-1
 ang=float(np.rad2deg(np.arccos(np.clip(up(z[:,1]),-1.,1.).min())))
 distance=float(x[-1]);later=float(x[-1]-x[-31])
 contacts=z[:,[4,9],13];air=np.zeros(2,int);lastfoot=-1;events=[]
 high=r['info'][:,10:12]-at[:,1:]
 for j in range(len(q)):
  for i in (0,1):
   if contacts[j,i]and air[i]>=3 and lastfoot!=i and high[j-air[i]:j,i].max()>.018:
    events.append(j);lastfoot=i
  air=np.where(contacts[j]>.5,0,air+1)
 passed=standing and exceeded>.3 and later>.22 and abs(q[-1,0])<.85 and len(events)>=int(.039*len(q))
 score=float(x[loss]+.6*standing+.55*passed-.19*abs(q[loss,0])+.024*len(events))
 return dict(success=int(passed),standing=int(standing),metres=distance,progress=float(x[loss]),lateral=float(abs(q[-1,0])),
  highest_ground_m=float(at[:,0].max()),min_hip=float(ht.min()),clear_of_course_m=float(exceeded),
  steps=len(events),max_tilt_deg=ang,hit=int(bumper.any()),last_second=later,peak_gap_mm=float(z[:,:,22].max()*1000),score=score)
def validation(actor,stage=1.):
 paths=['ramp','bars','stairs','rough','mixed']*4
 b=run(actor,paths,len(paths),4343,.93,11.5)
 rows=[report(rollout.episode(b,i)) for i in range(len(paths))]
 return np.mean([[s[k]for k in 'standing progress lateral steps success min_hip score'.split()]for s in rows],axis=0)
if __name__=='__main__':
 train.Walk=Trail;train.validate=validation
 train.valid_columns='standing progress lateral steps success min_hip score'
 train.rating=lambda x:x[-1]+2*x[0]+x[4]
 train.main()
