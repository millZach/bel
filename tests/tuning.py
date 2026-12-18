"""Development sweeps only. Selection and final evaluation must use different trials."""
from rollout import *
import argparse,csv,time,json,sys
def push_data(n,seed,strength,dir,width,variation=1.,fast=.73,slow=.53):
 rng=np.random.default_rng(seed+6559)
 c,s,p=conditions(n,seed,low=slow,high=fast,variation=variation)
 angle=np.radians(dir+rng.uniform(-width,width,n))
 impulse=np.stack((np.sin(angle),-np.cos(angle),np.zeros(n)),1).astype('f')
 impulse*=rng.uniform(.94,1.06,(n,1))*strength
 return c,s,p,impulse
def attempt(path,n=16,seed=871,method='center',delay=15,blend=.21,stable=12,dir=0,width=17,strength=91,seconds=10.,wait=54,back=None,threads=2,variation=1.,walk='runs/walk01/best.npz',**kw):
 c,s,p,f=push_data(n,seed,strength,dir,width,variation)
 return simulate(walk,c,s,p,seconds,threads,push={wait:f},recovery=path,method=method,back=back,
               delay=delay,wait_blend=blend,stable=stable,**kw)
def report(b):
 m=[metrics(episode(b,i))for i in range(len(b['state']))]
 s=lambda k:sum(x[k] for x in m)
 mean=lambda k:round(float(np.mean([x[k]for x in m if x['recovered']])),3) if s('recovered')else None
 z=b['state'];upside=up(z[:,:,1]).min(1)<-.55
 return dict(hits=s('hit'),rose=sum(x['rose_s']>0 for x in m),switch=sum(x['resume_s']>0 for x in m),
   success=s('recovered'),finish=s('finish'),inverted=int(upside.sum()),standtime=mean('resume_s'),forward=mean('after'),
   peak_gap=round(1000.*max(x['max_pivot_gap']for x in m),2)),m
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('runs',nargs='+');p.add_argument('--n',type=int,default=16);p.add_argument('--seed',type=int,default=871)
 p.add_argument('--method',default='center');p.add_argument('--back');p.add_argument('--back-method');
 p.add_argument('--iteration',type=int,default=16);p.add_argument('--correction',type=int,default=5);p.add_argument('--wait',type=int,default=54)
 p.add_argument('--delay',type=int,nargs='+',default=[15]);p.add_argument('--blend',type=float,default=.21)
 p.add_argument('--stable',type=int,default=12);p.add_argument('--dir',type=float,default=0.);p.add_argument('--width',type=float,default=17.)
 p.add_argument('--strength',type=float,default=91.);p.add_argument('--seconds',type=float,default=10.);p.add_argument('--threads',type=int,default=2)
 p.add_argument('--save');a=vars(p.parse_args());paths=a.pop('runs');delays=a.pop('delay');save=a.pop('save')
 for path in paths:
  for delay in delays:
   b=attempt(path,delay=delay,**a)
   r,m=report(b)
   print(path,delay,r,flush=True)
   if save:
    folder=Path('checks')/save/(Path(path).parent.name+'-'+Path(path).stem+'-'+str(delay));folder.mkdir(parents=True,exist_ok=True)
    (folder/'settings.json').write_text(json.dumps(dict(recovery=path,delay=delay,**a),indent=2)+'\n')
    with (folder/'stats.csv').open('w')as f:
     writer=csv.DictWriter(f,fieldnames=list(m[0]));writer.writeheader();writer.writerows(m)
    for i in [0,int(np.argmax([x['recovered']for x in m])),int(np.argmin([x['recovered']for x in m]))]:
     write(folder/f'{i:03d}.npz',b,i,trial=i,network=path)
