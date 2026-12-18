from hike import *
from replay import repeat
from rollout import episode,write
import csv,argparse,json,hashlib
from verify_batch import solve,power

def check_commands(actor, group, probes):
 # Reconstitute the exact batch for each decision. The flat control gets
 # only its usual sensors. Terrain feedback gets the same 128 input slots.
 assert HULL == 'course' and not group['impulse'].any() and not group['mode'].any()
 assert (group['settings'][:,:2] == [30,120]).all()
 assert np.array_equal(group['desired'][:,0],rest(len(group['state'])))
 assert np.array_equal(group['clock'][:,0],group['phase0'])
 assert (group['pace'] == np.float32(.63)).all()
 scan=terrain.Scan(group['terrain'])
 for j in range(1,group['state'].shape[1]):
  z=group['state'][:,j-1]
  target=group['desired'][:,j-1]
  v=group['pace'][:,j]
  phase=group['clock'][:,j-1]
  if probes:o,_=probe(z,target,v,phase,heights=scan(z))
  else:o,_=sense(z,target,v,phase)
  raw=actor.call(o)
  assert np.array_equal(raw,group['raw'][:,j]),j
  assert np.array_equal(command(target,raw),group['desired'][:,j]),j
  assert np.array_equal(phase+np.float32(2*np.pi/30.)*cadence(v),group['clock'][:,j]),j

def review(f,z):
 # The older step and finish rules still apply. In addition, reject
 # losses of support posture between observations at the 120 Hz solve.
 row=report(f)
 torque=power(z,f['config'])
 assert torque['worst_excess_Nm']<.02 and np.isfinite(z).all()
 floor=f['terrain']
 terrain_z=terrain.sample(floor[None],-z[None,:,0,1])[0]
 clear=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)<.5
 height=z[:,0,2]-terrain_z
 okay=clear & (height>.78) & (up(z[:,0])>.70) & (up(z[:,1])>.66)
 row.update(verified=1,success_120=int(row['success'] and okay.all()),
     standing_120=int(okay.all()),hit_120=int(not clear.all()),
     min_hip_120=float(height.min()),peak_gap_120_mm=float(z[:,:,22].max()*1000.),**torque)
 return row

def check(path,name,n,seed,difficulty,probes,seconds,threads,routes):
 folder=Path('evaluation')/name;folder.mkdir(parents=True,exist_ok=False)
 result=dict(actor=path,count=n,seed=seed,scale=difficulty,probes=probes,seconds=seconds,courses={})
 actor=load(path)
 result.update(actor_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),geometry=HULL,
     decisions_per_trial=round(seconds*30),solver_steps_per_trial=4*round(seconds*30),course_hashes={})
 for k in routes:
  b=run(path,k,n,seed,difficulty,seconds,threads=threads,feedback=probes)
  check_commands(actor,b,probes)
  result['course_hashes'][k]=hashlib.sha256(b['terrain'].tobytes()+b['config'].tobytes()+b['phase0'].tobytes()+b['pace'].tobytes()).hexdigest()
  substeps=solve(b,threads)
  rows=[dict(id=i,**review(episode(b,i),z))for i,z in enumerate(substeps)]
  with (folder/(k+'.csv')).open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  out={field:float(np.mean([r[field] for r in rows])) for field in rows[0]if field!='id'}
  for field in ('standing','success','hit','standing_120','success_120','hit_120','verified'):out[field]=int(sum(r[field]for r in rows))
  print(k,out['success_120'],'verified passes',out['success'],'at 30 Hz',out['standing'],'standing',round(out['metres'],2),'m',round(out['steps'],1),'steps',round(out['highest_ground_m'],2),'high',flush=True)
  for title,idx in [('first',0),('top',int(np.argmax([r['score']for r in rows]))),('low',int(np.argmin([r['score']for r in rows])))]:
   q=episode(b,idx);assert np.array_equal(repeat(q,True),substeps[idx])
   write(folder/(k+'-'+title+'.npz'),b,idx,slot=idx,model=path,scale=difficulty,probes=probes,course=k)
  result['courses'][k]=out
  del b,substeps
 (folder/'report.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('name');p.add_argument('--n',type=int,default=48)
 p.add_argument('--seed',type=int,default=720983);p.add_argument('--difficulty',type=float,default=1.);p.add_argument('--probes',action='store_true')
 p.add_argument('--seconds',type=float,default=16.);p.add_argument('--threads',type=int,default=5);p.add_argument('--routes',nargs='+',default=terrain.NAMES)
 check(**vars(p.parse_args()))
