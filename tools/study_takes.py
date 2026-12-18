"""Repeatable demonstration trials for the film. The camera never moves a body."""
from rollout import *
import json
from pathlib import Path
def proxy(run,label,condition,impulse=None,seconds=6,tag='',noise=0.,seed=381):
 c,s,p=condition;iters=16;pos=5
 data=simulate(run,c,s,p,seconds=seconds,threads=1,seed=seed,noise=noise,push=impulse,iteration=iters,correction=pos)
 write(f'takes/{label}.npz',data,0,policy=run,kind=tag,rng_seed=seed,noise=noise)
 return metrics(episode(data,0))
def unpowered(root,q,c,seconds=3.):
 n=len(c);samples=[];r=[]
 with Batch(n,threads=1,iterations=16,corrections=5) as b:
  z=b.reset(c,q)
  for i in range(int(seconds*30)+1):
   if i:z=b.advance(None)
   samples.append(z[0].copy());r.append(sense(z,q,0.,0.)[1][0])
 nt=len(samples)
 np.savez_compressed(root/'unpowered.npz',state=np.asarray(samples),desired=np.repeat(q[0][None],nt,axis=0),
  config=c[0],info=np.asarray(r),impulse=np.zeros((nt,3),'f'),mode=np.full(nt,-1),settings=np.array([30,120,16,5]),kind='passive',policy='off')
def main():
 root=Path('takes');root.mkdir(exist_ok=True)
 # Identical body, clock and speed for the training progression.
 with np.load('checks/learn-0120.npz') as clip:
  cond=clip['config'][None],clip['speed'][None],clip['phase0'][None]
 n=1
 unpowered(root,rest(n),cond[0])
 results={}
 for model in ('0000','0040','0080','0120','0600'):
  results[model]=proxy('runs/walk01/'+model+'.npz','walk-'+model,cond,tag='frozen checkpoint')
 results['noisy']=proxy('runs/walk01/0000.npz','untrained',cond,tag='untrained checkpoint with exploration',noise=.42)
 f=np.zeros((n,3),'f');f[0,:2]=[7.2,-16.4972725]
 for agent,tag in [('hold','pose'),('runs/walk01/0600.npz','walking')]:
  results[tag]=proxy(agent,'push-'+tag,cond,impulse={63:f},seconds=7,tag='matched 18 Ns shove')
 results['ordinary']=proxy('runs/walk01/0600.npz','walk-free',cond,seconds=12,tag='uninterrupted walk')
 for k,m in results.items():
  print(k,round(m['metres'],2),m['steps'],m['hit_s'],round(m['stance_drift']*1000,1))
 (root/'walk.json').write_text(json.dumps(results,indent=2,default=float)+'\n')
if __name__=='__main__':main()
