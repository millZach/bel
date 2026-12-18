"""Test steering and braking without selecting from these trials."""
from nav import *
from rollout import episode,write
import csv,argparse
def scores(r,kind):
 z=r['state'];v=r['pace'];h=r['bearing'];t=np.arange(len(z))/30.
 q=heading(z)
 actual=r['info'][:,3:5]
 x,y=rotate(actual[:,0],actual[:,1],h)
 err=np.degrees(wrap(q-h))
 move=(v>.39)&(t>1.)
 stopped=(v<.02)&(t>4.)
 if stopped.any():
  hold=np.flatnonzero(stopped)[17:-4]
  dz=np.diff(z[hold,0,:2],axis=0)
  drifting=np.linalg.norm(z[hold,0,:2]-z[hold[:1],0,:2],axis=1)
  path=float(np.linalg.norm(dz,axis=1).sum())
  drift=float(drifting.max());end=float(np.linalg.norm(actual[hold],axis=1).mean())
  stable=float((z[hold][:,[4,9],13].sum(1)==2).mean())
 else:path=drift=end=0.;stable=1.
 bad=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 beta=(t<5.56) if kind=='demo' else (t<9.6)
 idx=int(np.nonzero(beta)[0][-1])
 reached=float(np.degrees(q[idx]))
 speed_err=float(np.mean(abs(-y[move]-v[move])))
 lat=float(np.mean(abs(x[move])))
 head_mae=float(np.mean(abs(err[move])))
 dx=float(z[-1,0,0]);dy=float(z[-1,0,1])
 def pace(a,b):
  samples=(t>=a)&(t<b)
  return float(-y[samples].mean()) if samples.any() else None
 first=pace(1.05,1.83);fast=pace(3.4,5.2);last=pace(10.4,12.7)
 up_ok=not bad.any() and z[:,0,2].min()>.78
 return dict(success=int(up_ok and speed_err<.19 and head_mae<14. and drift<.20 and end<.14 and last>.33),
    upright=int(up_ok),body=int(bad.any()),yaw_mae_deg=head_mae,turn_deg=reached,requested_deg=float(np.degrees(h[idx])),
    at_end_deg=float(np.degrees(q[-1])),resumed=last,initial=first,fast=fast,speed_mae=speed_err,side_mae=lat,
    halt_drift=drift,halt_speed=end,halt_path=path,both_planted=stable,dx=dx,dy=dy,
    walk_m=float((-y.sum())/30.),max_gap=float(z[:,:,22].max()))
def run(policy,name,count,seed,profiles,threads):
 folder=Path('evaluation')/name;folder.mkdir(exist_ok=False,parents=True)
 out=dict(policy=policy,sha256=hashlib.sha256(Path(policy).read_bytes()).hexdigest(),seed=seed,count=count,profiles={})
 for kind in profiles:
  c,s,p=rollout.conditions(count,seed)
  v,h=profile(450,count,kind)
  r=evaluate(policy,c,v,h,p,threads)
  rows=[dict(id=i,**scores(episode(r,i),kind))for i in range(count)]
  with (folder/(kind+'.csv')).open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  m={k:float(np.mean([row[k]for row in rows])) for k in rows[0] if k not in ('id','success','upright','body')}
  for k in ('success','upright','body'):m[k]=sum(int(row[k])for row in rows)
  m['turn_abs_mean']=float(np.mean([abs(row['turn_deg'])for row in rows]))
  print(kind,name,'strict',m['success'],'up',m['upright'],'turn',round(m['turn_abs_mean'],1),'err',round(m['yaw_mae_deg'],1),'speed error',round(m['speed_mae'],3),'halt drift',round(m['halt_drift'],3),flush=True)
  out['profiles'][kind]=m
  for title,k in [('first',0),('largest-error',int(np.argmax([x['yaw_mae_deg'] for x in rows])))]:
   write(folder/(kind+'-'+title+'.npz'),r,k,slot=k,model=policy,profile=kind)
 (folder/'report.json').write_text(json.dumps(out,indent=2,default=float)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('policy');p.add_argument('name');p.add_argument('--count',type=int,default=48)
 p.add_argument('--seed',type=int,default=456219);p.add_argument('--threads',type=int,default=5)
 p.add_argument('--profiles',nargs='+',default=['demo','turn','stop','straight'])
 run(**vars(p.parse_args()))
