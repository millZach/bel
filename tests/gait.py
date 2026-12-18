"""Development comparisons. Final reporting uses fresh random seeds."""
from rollout import *
import argparse,csv
def trial(path,n=32,seed=7183,pulse=0,seconds=7.,variation=1.,v=.63,threads=2):
 c,speed,phase=conditions(n,seed,v,variation=variation)
 p=np.zeros((n,3),'f');p[:,0]=pulse*np.sin(2*np.pi*np.arange(n)/n);p[:,1]=-pulse*np.cos(2*np.pi*np.arange(n)/n)
 return simulate(path,c,speed,phase,seconds=seconds,threads=threads,push={60:p})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--n',type=int,default=32)
 p.add_argument('--seed',type=int,default=7183);p.add_argument('--push',type=float,nargs='+',default=[0,18,32,65])
 p.add_argument('--save');p.add_argument('--seconds',type=float,default=7.)
 args=p.parse_args()
 for pulse in args.push:
  b=trial(args.path,args.n,args.seed,pulse,args.seconds)
  rows=[metrics(episode(b,i))for i in range(args.n)]
  print(pulse,'N',args.n, 'means', {k:round(float(np.mean([r[k]for r in rows])),4)for k in ('success','metres','lateral','steps','mean_swing','stance_drift','contact_speed','other','hit','finish')})
  if args.save:
   d=ROOT/'checks'/args.save;d.mkdir(exist_ok=True,parents=True)
   with (d/f'{pulse:g}.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
   for i in [0,1,args.n//4,args.n//2]:
    write(d/f'trial_{pulse:g}_{i:02d}.npz',b,i,policy=args.path)
