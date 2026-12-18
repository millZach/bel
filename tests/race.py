"""Frozen running policy trials. Count alternation and actual unsupported intervals."""
from sprint import *
from replay import repeat
from rollout import write
import argparse,csv
from verify_batch import solve, power
from tempo import quality
def ranges(air):
 idx=np.diff(np.r_[False,air,False].astype(int))
 return list(zip(np.flatnonzero(idx==1).tolist(),np.flatnonzero(idx==-1).tolist()))
def verify(clip,z=None):
 if z is None:z=repeat(clip,True)
 team=z[384:];f=team[:,[4,9],:];clear=f[:,:,14:16].min((1,2))
 air=(team[:,:,13].max(1)==0.)&(clear>.003)
 bursts=[(a+384,b+384)for a,b in ranges(air)if b-a>=5]
 other=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)
 g=float(clip['config'][2]);assert g>9.80 and g<9.82
 assert not np.any(clip['impulse'])and np.all(clip['mode']==0)
 angular=quality(clip)
 team=z[384:]
 sec=(len(team)-1)/120.
 feet=team[:,[4,9],13]>.5
 clean=(clear>.005)&(team[:,:,13].max(1)<.5)
 # Directly count landings separated by a measurable swing above the floor.
 events=[]
 for side in range(2):
  gap=~feet[:,side]
  for a,b in ranges(gap):
   if a==0 or b+4>=len(gap) or b-a<12 or not feet[b:b+4,side].all():continue
   if f[a:b,side,14:16].min(1).max()<.025 or f[a-1,side,1]-f[b,side,1]<.12:continue
   events.append((b,side))
 steps=[]
 for e in sorted(events):
  if not steps or e[1]!=steps[-1][1]:steps.append(e)
 strict_bursts=[(a,b)for a,b in ranges(clean)if b-a>=6]
 speed=float((team[0,0,1]-team[-1,0,1])/sec)
 torque=power(z,clip['config'])
 strict=bool(speed>=1.85 and not other.any() and z[:,0,2].min()>.70 and up(z[:,1]).min()>.52
   and len(steps)>=int(2.25*sec)and len(strict_bursts)>=max(3,int(1.25*sec))
   and clean.mean()>.095 and torque['worst_excess_Nm']<.02)
 return dict(passed_120=strict,strict_flights=len(strict_bursts),steps_120=len(steps),
  strict_flight_fraction=float(clean.mean()),**angular,**torque,identical=True,substeps=len(z)-1,hz=120,bursts=bursts,non_boot_hits=int((other>.5).sum()),
  peak_air_m=float(clear.max()),flight_ratio=float(air.mean()),worst_gap_mm=float(z[:,:,22].max()*1000.),
  speed=float((team[0,0,1]-team[-1,0,1])*120/(len(team)-1)))
def test(path,name,n,seed,seconds,speeds,threads):
 d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
 result=dict(policy=path,n=n,seed=seed,seconds=seconds,geometry=HULL,tests={})
 for v in speeds:
  key=f'pace-{round(v*100):03d}'
  b=race(path,n=n,seed=seed,pace=v,seconds=seconds,threads=threads)
  rows=[dict(id=i,**assess(episode(b,i)))for i in range(n)]
  with (d/(key+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  summary={k:float(np.mean([r[k]for r in rows]))for k in rows[0]if k!='id'}
  summary['passes']=sum(r['success']for r in rows);summary['stood']=sum(r['upright']for r in rows)
  states=solve(b,threads)
  verified=[verify(episode(b,i),states[i])for i in range(n)]
  summary['first']=verify(episode(b,0));assert summary['first']==verified[0]
  del states
  summary['substeps']={k:float(np.mean([r[k]for r in verified])) for k in verified[0]if k!='bursts'}
  summary['substeps']['passed_120']=sum(r['passed_120'] for r in verified)
  with (d/(key+'-120.csv')).open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=['id',*summary['substeps']]);w.writeheader()
   for i,q in enumerate(verified):
    w.writerow({'id':i,**{k:v for k,v in q.items()if k!='bursts'}})
  result['tests'][key]=summary
  for title,i in [('first',0),('lowest',int(np.argmin([x['score']for x in rows])))]:
   write(d/(key+'-'+title+'.npz'),b,i,slot=i,model=path,command_speed=v)
  print(key,'pass',summary['passes'],'up',summary['stood'],'speed',round(summary['speed'],3),'m/s','flights',round(summary['flights'],1),'counted steps',round(summary['footfalls'],1),'first',len(summary['first']['bursts']),'confirmed',round(summary['first']['flight_ratio'],3),'air','120Hz',summary['substeps']['passed_120'],'of',n,'elbow',round(summary['substeps']['elbow_bend_deg'],1),'lean',round(summary['substeps']['forward_lean_deg'],1),flush=True)
 (d/'report.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('name');p.add_argument('--n',type=int,default=48)
 p.add_argument('--seed',type=int,default=449630);p.add_argument('--seconds',type=float,default=12.)
 p.add_argument('--speeds',nargs='+',type=float,default=[1.95,2.25,2.5,2.9]);p.add_argument('--threads',type=int,default=5)
 test(**vars(p.parse_args()))
