"""Recovery from gravity drops. No get-up keyframes or motion targets."""
from env import *
from learning import Agent,load
import csv,time,argparse,json
RISE_SCALE=np.array([.62,.23,.26]+[1.3,.4,.23,1.23,.56,.28,1.37,.54,.93]*2,'f')
def rise_command(prev,a):
 act=np.clip(a,-2.4,2.4)
 want=np.clip(BASE+RISE_SCALE*act,LO,HI)
 return prev+.255*(want-prev)
def measure(z,o,r):
 # Feet, shoulders and knees are actual simulated contacts. Having a tall head
 # alone does not constitute getting back to a stable stance.
 leg=np.maximum(0,r[:,10:12]).mean(1)
 head=r[:,17];hip=z[:,0,2];feet=r[:,10:12]
 contacts=z[:,(4,9),13].sum(1)
 foot_up=.5*(o[:,98]+o[:,116])
 uc=np.clip(o[:,11],-.5,1.);uh=np.clip(o[:,6],-.5,1.)
 com=r[:,:2];base=z[:,[4,9],:2].mean(1)
 base[:,1]-=.055
 offset=np.linalg.norm(com-base,axis=1)
 shift=np.exp(-4.*offset**2)
 floor=(z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5)
 h=np.clip((hip-.18)/.87,0,1);g=np.clip((head-.19)/1.47,0,1)
 centered=(h>.82)&(uc>.8)&(uh>.77)&(foot_up>.65)&(~floor)&(contacts>0)
 v=np.square(r[:,3:6]).sum(1)
 balanced=centered&(offset<.21)&(v<.42)&(contacts==2)&(np.abs(o[:,15:21]).max(1)<.53)
 standing=balanced&(hip>.94)&(uc>.91)&(uh>.85)
 # Taller, supported and centered poses are progressively more valuable.
 potential=1.6*h+.87*g+.32*uh+.38*uc+.38*shift-.32*leg+.22*foot_up
 active=np.clip((h-.53)*3.,0,1)
 face=np.clip(-o[:,8],0,1)
 bonus=active*(.42*face+.45*np.exp(-1.8*v)+.37*contacts+.26*np.exp(-6.5*offset**2))
 # Penalties penalize jumps off the ground and unstable arm bracing.
 dynamic=.012*np.sum(o[:,15:21]**2,1)+.027*v+.006*np.mean(o[:,49:70]**2,1)
 dynamic+=.011*r[:,7]+.000011*r[:,6]+.07*np.sum(z[:,[4,9],13]*np.minimum(r[:,8:10]**2,3),1)
 quality=potential+.26*(head>1.26)+bonus+.55*centered+.43*balanced+.31*standing-np.minimum(dynamic,2.)
 quality-=active*(.11*np.mean(o[:,28:49]**2,1)+.18*np.abs(1+o[:,8]))
 return potential,quality,centered,standing
def drops(rng,kind,level,side):
 n=len(kind);u=level
 def rand(a,b):return rng.uniform(a,b,n)
 c=config(n,friction=rand(.88-.14*u,.98+.08*u),strength=rand(.99-.06*u,1.01+.07*u),
   weight=rand(.99-.05*u,1.01+.06*u),height=-rand(.008,.073+.12*u),yaw=rand(-.065-.24*u,.065+.24*u),
   roll=rand(-.07-.21*u,.07+.21*u),wx=rand(-.32-.55*u,.32+.55*u),wy=rand(-.21-.32*u,.21+.32*u))
 # Initial conditions range from a deep knee bend to a drop onto the back or the chest.
 q=rest(n);q+=rng.standard_normal(q.shape,dtype='f')*SCALE*(.045+.115*u)
 direction=(np.where(side==0,-1,1) if isinstance(side,np.ndarray) else side)
 c[:,3]=rand(1.42-.33*u,1.63+.28*u)*direction
 mid=kind==1;deep=kind==2
 c[mid,3]=rand(.51,1.32)[mid]*(direction[mid] if isinstance(direction,np.ndarray) else direction)
 c[:,3]=np.where(deep,rand(-.20,.25),c[:,3])
 q[:,0]=np.where(deep,rand(.08,.55),q[:,0])
 flex=rand(.6,2.05)
 for j,s in ((3,-1),(12,1)):
  q[:,j]=np.where(deep,-.55*flex-.05,q[:,j])
  q[:,j+3]=np.where(deep,flex,q[:,j+3])
  q[:,j+4]=np.where(deep,np.maximum(-.8,-.45*flex),q[:,j+4])
  # Vary arm placement at the start, without moving the torso after release.
  q[:,j+6]+=rand(-.5,.24)*(.36+.64*u)
 return c,np.clip(q,LO,HI)
class Rise:
 def __init__(self,n,seed,threads,side='prone',level=.0):
  self.n=n;self.b=Batch(n,threads=threads,iterations=16,corrections=5)
  self.rng=np.random.default_rng(seed);self.side=side
  self.ct=np.zeros(n,np.int32);self.limit=self.ct.copy()
  self.phase=np.zeros(n,'f');self.target=rest(n);self.level=level
  self.pot=self.phase.copy();self.stood=self.ct.copy();self.kind=self.ct.copy()
  self.reset(np.ones(n,bool))
 def reset(self,mask):
  if not mask.any():return
  n=self.n;u=self.level
  k=self.rng.choice(3,size=n,p=[.54+.33*u,.21-.13*u,.25-.20*u])
  direction=self.rng.integers(2,size=n) if self.side=='either' else (1 if self.side=='prone' else -1)
  c,q=drops(self.rng,k,u,direction)
  self.kind[mask]=k[mask];self.b.reset(c,q,mask);self.ct[mask]=0;self.stood[mask]=0
  self.limit[mask]=self.rng.integers(99,151,size=int(mask.sum()))
  self.phase[mask]=self.rng.uniform(0,2*np.pi,mask.sum())
  self.target[mask]=q[mask]
  z=self.b.out[mask];o,r=sense(z,self.target[mask],0.,self.phase[mask])
  self.pot[mask]=measure(z,o,r)[0]
 def observe(self):return sense(self.b.out,self.target,0.,self.phase)[0]
 def step(self,a):
  p=rise_command(self.target,a)
  z=self.b.advance(p);self.ct+=1;self.phase+=np.float32(2*np.pi/(30*1.35))
  obs,r=sense(z,p,0.,self.phase)
  pot,quality,centered,stood=measure(z,obs,r)
  slew=np.mean(((p-self.target)/RISE_SCALE)**2,axis=1)
  reward=.041*(quality-1.9)-.015*slew+.285*(pot-self.pot)
  self.stood=np.where(stood,self.stood+1,0);self.pot=pot;self.target=p
  out=(self.ct>=self.limit)|(r[:,16]>.10)
  test=self.kind==0
  stats=(int(out.sum()),(out&test).sum(),(test&centered).sum()/max(test.sum(),1),(test&stood).sum()/max(test.sum(),1),z[test,0,2].mean() if test.any() else 0,
        r[test,17].mean() if test.any() else 0,quality.mean(),r[:,16].max())
  if out.any():
   self.reset(out);obs[out]=sense(self.b.out[out],self.target[out],0.,self.phase[out])[0]
  return obs,reward.astype('f'),out,stats
def validate(actor,side,n=36,level=.48,seconds=5.,seed=1234):
 rng=np.random.default_rng(seed)
 direction=np.arange(n)%2 if side=='either' else (1 if side=='prone' else -1)
 c,q=drops(rng,np.zeros(n),level,direction);phase=rng.uniform(0,2*np.pi,n).astype('f')
 upcount=np.zeros(n);standing=np.zeros(n);record=[];peak=np.zeros(n);first=np.full(n,999)
 with Batch(n,iterations=16,corrections=5) as b:
  z=b.reset(c,q)
  for t in range(round(seconds*30)):
   o,r=sense(z,q,0.,phase);a=actor.call(o);q=rise_command(q,a)
   z=b.advance(q);phase+=np.float32(2*np.pi/(30*1.35))
   o,r=sense(z,q,0.,phase)
   pot,quality,centered,stood=measure(z,o,r)
   upcount=np.where(centered,upcount+1,0);standing=np.where(stood,standing+1,0)
   peak=np.maximum(peak,standing);first=np.where((standing>=12)&(first==999),t/30.,first)
   record.append([pot.mean(),quality.mean(),np.mean(z[:,0,2]),r[:,17].mean(),centered.mean(),stood.mean()])
 stats=np.mean(record[-45:],0)
 return [*stats,(peak>=12).mean(),(standing>=12).mean(),np.mean(first[first<999]) if np.any(first<999) else 0]
def main():
 p=argparse.ArgumentParser()
 p.add_argument('run');p.add_argument('--side',default='prone',choices=['prone','back','either'])
 p.add_argument('--seed',type=int,default=454);p.add_argument('--threads',type=int,default=6)
 p.add_argument('--updates',type=int,default=1200);p.add_argument('--n',type=int,default=192)
 p.add_argument('--h',type=int,default=48);p.add_argument('--std',type=float,default=.53)
 p.add_argument('--endstd',type=float,default=.20);p.add_argument('--level',type=float,default=0.)
 p.add_argument('--validate',type=int,default=60);p.add_argument('--init')
 p.add_argument('--gamma',type=float,default=.984);p.add_argument('--lam',type=float,default=.95)
 args=p.parse_args();n=args.n;h=args.h;side=args.side
 d=ROOT/'runs'/args.run;d.mkdir(parents=True,exist_ok=False)
 (d/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
 rng=np.random.default_rng(args.seed);a=Agent(args.seed,(96,80));a.maxlr=.00086;a.vlr=.0012
 if args.init:a.restore(args.init,False)
 env=Rise(n,args.seed+31,args.threads,side,args.level)
 x=env.observe();episodes=0;window=[];t0=time.time();best=-1e9
 X,A,M,R,D=roll=[np.empty((h,n,k),'f')for k in (128,21,21)]+[np.empty((h,n),'f'),np.empty((h,n),bool)]
 f=(d/'history.csv').open('w',newline='',buffering=1)
 row=csv.writer(f);row.writerow('update steps seconds episodes sigma difficulty sps reward dropped centered stood hip head quality gap explained kl clip gradient lr optim_steps'.split())
 check=(d/'validation.csv').open('w',newline='',buffering=1)
 evaluate=csv.writer(check);evaluate.writerow('update seconds potential quality hip head centered stood everstable endstable first_s'.split())
 sd0=np.array([.98,.53,.52]+[1.,.72,.55,1.,.98,.59,1.,.75,.88]*2,'f')
 a.save(d/'0000.npz',0,0,sd0*args.std,args.level)
 for it in range(1,args.updates+1):
  level=min(1.,args.level+it/(args.updates*.85))
  sigma=args.std+(args.endstd-args.std)*min(1.,it/(args.updates*.96));env.level=level;sd=sd0*sigma
  stats=[]
  for t in range(h):
   X[t]=x;M[t]=a.a.call(x);A[t]=M[t]+sd*rng.standard_normal(M[t].shape,dtype='f')
   x,R[t],D[t],numbers=env.step(A[t]);stats.append(numbers)
  metrics=a.update(roll,x,sd,4,768,args.gamma,args.lam)
  st=np.array(stats);episodes+=int(st[:,0].sum());step=it*n*h;total=time.time()-t0
  vals=[it,step,round(total,2),episodes,sigma,level,step/total,R.mean(),st[:,1].sum(),*st[:,2:].mean(0),*metrics]
  row.writerow(vals);window.append(vals)
  if it in (1,5) or it%10==0:
   avg=np.mean(window,0);window=[]
   print(f'{it:04d}  {episodes}  {step/total:5.0f}/s  reward {avg[7]:5.3f}  upright {avg[9]:.2%}  stable {avg[10]:.2%}  hip {avg[11]:.2f}  head {avg[12]:.2f}  value {avg[15]:.3f}  KL {avg[16]:.3f}  lr {avg[-2]:.5f}',flush=True)
  if it in (1,10,30) or it%args.validate==0 or it==args.updates:
   a.save(d/f'{it:04d}.npz',it,step,sd,level);res=validate(a.a,side)
   evaluate.writerow([it,round(time.time()-t0,2),*res])
   score=res[1]+2*res[4]+2*res[6]+res[7]
   print('TEST',it,'potential, quality, hip, head, up, still, stable, finish, first',np.round(res,3),flush=True)
   if score>best:best=score;a.save(d/'best.npz',it,step,sd,level)
 f.close();check.close();env.b.close()
 print('FINISH',args.run,episodes,'episodes',it*n*h,'actions',round(time.time()-t0,2),'s',flush=True)
if __name__=='__main__':main()
