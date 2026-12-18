"""Learn a forward walking policy from contact, progress and stability rewards."""
from pathlib import Path
import argparse,time,csv,sys,json,os
from learning import Agent,load
from env import *
def validate(actor,episodes=18,seconds=6.,seed=500,stage=.5):
 rng=np.random.default_rng(seed)
 with Batch(episodes,threads=4,iterations=16,corrections=5) as b:
  conf=config(episodes,friction=rng.uniform(.80,1.,episodes),pitch=rng.uniform(-.016,.016,episodes),
              roll=rng.uniform(-.019,.019,episodes),weight=rng.uniform(.965,1.025,episodes))
  b.reset(conf);speed=np.linspace(.52,.72,episodes,dtype='f');phase=rng.uniform(0,2*np.pi,episodes).astype('f')
  target=rest(episodes);freq=.69+.27*speed
  alive=np.ones(episodes,bool);dist=np.zeros(episodes);side=np.zeros(episodes);count=np.zeros(episodes)
  score=np.zeros(episodes);landed=np.zeros(episodes);double=np.zeros(episodes);lift=np.zeros(episodes)
  prev=np.full(episodes,-1);air=np.zeros((episodes,2),int)
  for t in range(int(seconds*30)):
   obs,_=sense(b.out,target,speed,phase)
   p=command(target,actor.call(obs))
   z=b.advance(p);phase+=freq*(np.pi*2/30.)
   obs,r=sense(z,p,speed,phase)
   reward,fail=reward_walk(z,obs,r,target,p-target,stage)
   target=p
   alive&=~fail;dist[alive]=-z[alive,0,1];side[alive]=abs(z[alive,0,0]);count+=alive;score+=alive*reward
   contact=z[:,[4,9],13]>.5;double+=alive&contact.all(1)
   lift+=alive*r[:,10:12].max(1)
   for j in range(2):
    hit=alive&contact[:,j]&(air[:,j]>=3)&(prev!=j)
    landed+=hit;prev[hit]=j
   air=np.where(contact,0,air+1)
  return [alive.mean(),dist.mean(),side.mean(),landed.mean(),double.sum()/max(1,count.sum()),lift.sum()/max(1,count.sum()),score.mean()]
valid_columns='standing distance lateral steps double_support lift return'
def rating(res):return res[-1]+2*res[0]+res[3]*.3
def main(extend=None,make_agent=None):
 p=argparse.ArgumentParser()
 p.add_argument('run');p.add_argument('--n',type=int,default=192);p.add_argument('--h',type=int,default=36)
 p.add_argument('--threads',type=int,default=6);p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch',type=int,default=768)
 p.add_argument('--updates',type=int,default=720);p.add_argument('--seed',type=int,default=284);p.add_argument('--init');p.add_argument('--level',type=float,default=0.)
 p.add_argument('--std',type=float,default=.46);p.add_argument('--endstd',type=float,default=.215);p.add_argument('--validate',type=int,default=40);p.add_argument('--duration',type=int,default=180)
 p.add_argument('--gamma',type=float,default=.983);p.add_argument('--lam',type=float,default=.942)
 if extend is not None:extend(p)
 args=p.parse_args();n=args.n;h=args.h
 dest=ROOT/'runs'/args.run;dest.mkdir(parents=True,exist_ok=False)
 (dest/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
 rng=np.random.default_rng(args.seed);a=Agent(args.seed) if make_agent is None else make_agent(args)
 sequence=hasattr(a,'begin_sequence')
 if args.init:a.restore(args.init,False)
 env=Walk(n,args.seed+9,args.threads,args.duration)
 x=env.observe();episodes=0;window=[];t0=time.time();best=-1e9
 X,A,M,R,D=roll=[np.empty((h,n,k),'f')for k in (128,21,21)]+[np.empty((h,n),'f'),np.empty((h,n),bool)]
 f=(dest/'history.csv').open('w',newline='',buffering=1)
 row=csv.writer(f);row.writerow('update steps seconds episodes sigma difficulty sps reward duration failures forward displacement lift support height explained kl clip gradient lr optim_steps'.split())
 check=(dest/'validation.csv').open('w',newline='',buffering=1)
 evaluate=csv.writer(check);evaluate.writerow(('update seconds '+valid_columns).split())
 sd0=np.array([.65,.73,.62]+[1.,.89,.66,1.,.89,.72,.8,.6,.79]*2,'f')
 a.save(dest/'0000.npz',0,0,sd0*args.std,0.)
 for it in range(1,args.updates+1):
  level=min(1.,args.level+it/(args.updates*.82))
  sigma=args.std+(args.endstd-args.std)*min(1.,it/(args.updates*.96))
  env.level=level;sd=sd0*sigma
  stats=[]
  if sequence:a.begin_sequence(n)
  for t in range(h):
   X[t]=x;M[t]=a.decide(x) if sequence else a.a.call(x);A[t]=M[t]+sd*rng.standard_normal(M[t].shape,dtype='f')
   x,R[t],D[t],numbers=env.step(A[t])
   if sequence:a.reset_finished(D[t])
   stats.append(numbers)
  metrics=a.update(roll,x,sd,args.epochs,args.batch,args.gamma,args.lam)
  st=np.array(stats);ec=int(st[:,0].sum());episodes+=ec;step=it*n*h;total=time.time()-t0
  values=[it,step,round(total,2),episodes,sigma,level,step/total,R.mean(),st[:,2].sum()/max(1,ec),st[:,1].sum()/max(1,ec),st[:,4].mean(),st[:,3].sum()/max(1,ec),*st[:,5:].mean(0),*metrics]
  row.writerow(values)
  window.append(values)
  if it in [1,5] or it%10==0:
   avg=np.mean(window,0);window=[]
   print(f'{it:04d} trials {episodes}  {step/total:5.0f}/s  return {avg[7]:5.3f}  speed {avg[10]:5.2f}  lift {100*avg[12]:4.1f} cm  supports {avg[13]:4.2f}  critic {avg[15]:5.2f}  kl {avg[16]:5.3f}  lr {avg[19]:.5f}',flush=True)
  if it in (1,5,10,20) or it%args.validate==0 or it==args.updates:
   a.save(dest/f'{it:04d}.npz',it,step,sd,level)
   res=validate(a.a,stage=1.)
   evaluate.writerow([it,round(time.time()-t0,2),*res])
   score=rating(res)
   print('TEST',it,valid_columns,np.round(res,3),flush=True)
   if score>best:
    best=score;a.save(dest/'best.npz',it,step,sd,level)
 f.close();check.close();env.b.close()
 print('FINISH',args.run,episodes,'episodes',it*n*h,'actions',round(time.time()-t0,2),'s',flush=True)
if __name__=='__main__':main()
