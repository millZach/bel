"""Independent no-reset transition test and motor command checks."""
import numpy as np
import argparse,csv,json,hashlib
from pathlib import Path
from medley import route,sample,execute,split,guide
from learning import load
from rollout import episode,conditions,write,footfalls
from verify_batch import solve,power
from body import up,MASS,rest

def judge(f,z,ix):
 p=power(z,f['config']);hz=120
 assert p['worst_excess_Nm']<.02 and np.isfinite(z).all()
 hip=z[:,0];ts=np.arange(len(z))/hz
 com=np.einsum('k,tkj->tj',MASS,z[:,:,19:22])/MASS.sum()
 def span(a,b):return (ts>=a)&(ts<b)
 go=span(.57,ix[1]);race=span(ix[2]+.44,ix[3])
 wait=span(ix[6]+.56,ix[7]-.10);again=span(ix[8]+.34,ix[9])
 v=-np.gradient(com[:,1])*hz
 moves=[float(v[window].mean())for window in (go,race,again)]
 pause=float(np.linalg.norm(com[wait,:2]-com[wait][0,:2],axis=1).max())
 still=float(np.mean(abs(v[wait])))
 clear=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)==0
 flights=race&(z[:,:,13].max(1)==0)&(z[:,[4,9],14:16].min((1,2))>.005)
 touch=wait&(z[:,[4,9],13].sum(1)==2)
 support=float(touch.sum()/wait.sum())
 steps,_=footfalls(f);new=sum(u[0]>ix[8]*30 for u in steps)
 trace=float(np.max(abs(hip[:,0])))
 high=float(flights.sum()/race.sum())
 ok=bool(clear.all() and hip[:,2].min()>.73 and up(z[:,1]).min()>.57)
 passing=ok and moves[0]>.40 and moves[1]>3.85 and moves[2]>.40 and high>.095 and trace<.61 and new>=2 and pause<.15 and still<.14 and support>.75
 return dict(passed=int(passing),upright=int(ok),walk_mps=moves[0],run_mps=moves[1],after_mps=moves[2],pause_m=pause,still_mps=still,
  boots=support,restarted_steps=new,flight=high,peak_side_m=trace,travel=float(com[0,1]-com[-1,1]),joint_mm=float(z[:,:,22].max()*1000),**p)
def test(args):
 dest=Path('evaluation')/args.name;dest.mkdir(parents=True,exist_ok=False)
 n=args.n;c,_,ph=conditions(n,args.seed)
 speeds,ix=route(args.top,args.acc,args.brake)
 rows=[];go=load(args.walk);race=load(args.run);first=False
 for k in range(0,n,args.batch):
  group=sample(args.walk,args.run,c[k:k+args.batch],ph[k:k+args.batch],speeds,args.low,args.high,args.guide,args.iterations,args.corrections,args.threads)
  assert not group['mode'].any() and not group['impulse'].any()
  assert np.array_equal(group['desired'][:,0],rest(len(group['state'])))
  assert np.array_equal(group['clock'][:,0],group['phase0'])
  assert (group['pace'][:,1:]==speeds[None,:]).all()
  assert (group['blend'][:,1:]==split(speeds,args.low,args.high)[None,:]).all()
  sol=solve(group,args.threads)
  for j,s in enumerate(speeds,1):
   z=group['state'][:,j-1];h=guide(z,args.guide)
   assert np.array_equal(h,group['bearing'][:,j])
   q,w,r,hz=execute(go,race,z,group['desired'][:,j-1],group['clock'][:,j-1],group['pace'][:,j],h,split(s,args.low,args.high))
   assert np.array_equal(q,group['desired'][:,j]) and np.array_equal(w,group['raw_walk'][:,j]) and np.array_equal(r,group['raw_run'][:,j])
   assert np.array_equal(group['clock'][:,j-1]+np.float32(2*np.pi/30.)*hz,group['clock'][:,j])
  for j,states in enumerate(sol):
   result=judge(episode(group,j),states,ix);rows.append(dict(index=k+j,**result))
   def save(label):write(dest/(label+'.npz'),group,j,demands=ix,index=k+j,walk=args.walk,run=args.run)
   if k+j==0:save('first')
   if not first and result['passed']:save('pass');first=True
   if not result['passed']and not (dest/'miss.npz').exists():save('miss')
  del sol,group
 with (dest/'scores.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 values={k:np.array([x[k]for x in rows])for k in rows[0]}
 stats={k:(int(q.sum()) if k in ('passed','upright') else float(q.mean()))for k,q in values.items()if k!='index'}
 output=dict(**vars(args),starts_sha256=hashlib.sha256(c.tobytes()+ph.tobytes()).hexdigest(),
             onsets_s=ix.tolist(),actions_verified=n*len(speeds)*21,physics_steps_verified=n*len(speeds)*4,averages_and_counts=stats)
 for key in ('walk','run'):output[key+'_sha256']=hashlib.sha256(Path(vars(args)[key]).read_bytes()).hexdigest()
 (dest/'results.json').write_text(json.dumps(output,indent=2)+'\n');print({k:round(v,4)for k,v in stats.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name')
 p.add_argument('--walk',default='runs/nav01/best.npz');p.add_argument('--run',default='runs/relay01/0480.npz')
 for key,v in dict(n=8,batch=12,threads=2,seed=3861,iterations=224,corrections=22,top=5.18,acc=1.42,brake=1.12,low=.73,high=1.10,guide=.18).items():
  p.add_argument('--'+key,default=v,type=type(v))
 test(p.parse_args())
