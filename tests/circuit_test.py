"""Stage 1 of the obstacle course on fresh four-point starts.

Every request and motor command is rebuilt from the recorded states, then each
trial is replayed in a fresh world at 120 Hz. Stations are scored from the
replayed states: start, sprint, stop box and finish. No repositioning.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import circuit,driveout
from circuit import Plan,decide,crew,NETS,PLAN,SPRINT,RUN,STOP
from course import heading,wrap
from body import HULL,com,up
from rollout import episode,write
from verify_batch import solve,power
from trackmeet import gate
from starts import opening
BOX=(15.,20.);LINE=48.;EDGE=.61;PACE=4.4       # stop box, finish line, half lane width, speed to reach in the sprint
TOE,HEEL,ANK=-.255,.0785,.1924                 # sole ends in the boot's own frame, from the solver
def spin(q,p):
 w=q[...,:1];u=q[...,1:]
 return p+2.*np.cross(u,np.cross(u,p)+w*p)
def soles(z):
 # World y of the toe and heel of both boots at every tick.
 return np.stack([(z[:,j,:3]+spin(z[:,j,3:7],np.array([0.,y,-ANK])))[:,1] for j in (4,9) for y in (TOE,HEEL)],1)
def proof(b,nets,plan):
 """Rebuild every request, network output, motor command and clock from the recorded states alone."""
 actors=crew(nets);hold=int(b['hold'][0]);n=len(b['state']);p=Plan(n,**plan)
 assert (b['mode'][:,:hold+1]==5).all() and not b['mode'][:,hold+1:].any()
 assert not b['impulse'].any() and not b['config'][:,7:13].any()
 assert (b['desired'][:,:hold+1]==b['desired'][:,:1]).all() and (b['clock'][:,:hold+1]==b['phase0'][:,None]).all()
 for j in range(hold,b['state'].shape[1]-1):
  q,ph,r=decide(actors,p,b['state'][:,j],b['desired'][:,j],b['clock'][:,j],j-hold)
  assert np.array_equal(q,b['desired'][:,j+1]) and np.array_equal(ph,b['clock'][:,j+1])
  for k,x in r.items():assert np.array_equal(x,b[k][:,j+1]),k
def judge(f,z,side):
 hz=120;hold=int(f['hold']);k0=4*hold;run=z[k0:];n=len(run);tick=np.arange(n)
 c=com(run);far=c[0,1]-c[:,1];vel=np.gradient(c[:,:2],axis=0)*hz
 speed=np.linalg.norm(vel,axis=1);forward=-vel[:,1]
 smooth=np.convolve(forward,np.ones(30)/30.,'same')                # forward speed averaged over a quarter second
 stage=np.concatenate([[0],np.repeat(f['stage'][hold+1:],4)])[:n]
 strength=power(z,f['config'])
 hands=run[:,[6,11],13].max(1)>.5;other=run[:,[0,1,2,3,5,7,8,10],13].max(1)>.5
 planted=(run[:,[4,9],13]>.5).all(1)
 # After the hands leave the track only the boots may touch. From two seconds on the body must stay up.
 bad=other|(hands&(tick>28))|((tick>240)&((run[:,0,2]<.73)|(up(run[:,1])<.57)))
 fall=int(np.flatnonzero(bad)[0]) if bad.any() else None
 def before(k):return k is not None and (fall is None or fall>k)
 def first(mask):
  i=np.flatnonzero(mask);return int(i[0]) if len(i) else None
 def rest(a):
  # Still for one second: the centre of mass within 5 cm, under 0.10 m/s on average, both boots down.
  w=slice(a,a+hz+1)
  return a+hz<n and speed[w].mean()<.10 and np.linalg.norm(c[w,:2]-c[a,:2],axis=1).max()<.05 and planted[w].mean()>.9
 def settle(a,b):
  for k in range(a,max(a,b-hz),4):
   if rest(k):return k
 side_x=np.abs(run[:,0,0]);sole=c[0,1]-soles(run)
 a=opening(z[:k0+181],hold,side)
 kb=first(stage!=SPRINT);kr=first(stage>=RUN);kf=first(far>=LINE);ks=first(stage>=STOP)
 early=(tick<(n if kb is None else kb))&(far<=BOX[0])
 peak=float(smooth[early].max())
 sprint=bool(before(kb) and far[kb]<=BOX[0] and peak>=PACE)
 ka=settle(kb,n if kr is None else kr) if kb is not None else None
 inside=False;took=None
 if ka is not None:
  w=slice(ka,ka+hz+1)
  inside=bool(far[w].min()>=BOX[0] and far[w].max()<=BOX[1] and sole[w].min()>=BOX[0] and sole[w].max()<=BOX[1])
  slow=first(smooth[kb:]<=1.);took=None if slow is None else slow/hz
 box=bool(ka is not None and inside and before(ka+hz))
 kz=settle(ks,n) if ks is not None else None
 yaw=float(np.degrees(wrap(heading(run[-1:])-np.pi))[0])
 finish=bool(kf is not None and kz is not None and fall is None and far[kz:].min()>=LINE and abs(yaw)<=20.)
 ke=n if kf is None else kf+1;kx=int(np.argmax(side_x[:ke]));lane=bool(side_x[kx]<=EDGE)
 clean=bool(a['clean'] and sprint and box and finish and lane and strength['worst_excess_Nm']<.02)
 def at(x,k):return None if k is None else float(x[k])
 return dict(clean=int(clean),start=int(a['clean']),sprint=int(sprint),box=int(box),finish=int(finish),lane=int(lane),
  fell=int(fall is not None),fall_s=None if fall is None else fall/hz,fall_m=at(far,fall),fall_stage=None if fall is None else circuit.STAGES[min(8,stage[fall])],
  peak_mps=peak,brake_at_m=at(far,kb),entry_mps=at(smooth,None if kb is None else max(0,kb-15)),
  slow_s=took,slow_mps2=None if not took else (float(smooth[max(0,kb-15)])-1.)/took,
  stop_at_m=at(far,ka),stop_s=None if ka is None else ka/hz,brake_m=None if ka is None else float(far[ka]-far[kb]),
  toe_m=None if ka is None else float(sole[ka:ka+hz+1].max()),heel_m=None if ka is None else float(sole[ka:ka+hz+1].min()),
  finish_s=None if kf is None else gate(far,LINE),total_s=None if kz is None else kz/hz,end_m=float(far[-1]),
  end_yaw_deg=yaw,line_side_m=float(side_x[kx]),line_side_at_m=float(far[kx]),turn_side_m=None if kf is None else float(side_x[kf:].max()),
  far_m=float(far.max()),seconds=(n-1)/hz,release_ms=a['release_ms'],first_second_m=a['first_second_m'],
  joint_mm=float(z[:,:,22].max()*1000),**strength)
def test(args):
 dest=Path('evaluation')/args.name;dest.mkdir(parents=True,exist_ok=False)
 nets={k:getattr(args,k) for k in NETS};plan=dict(PLAN)
 for item in args.set:
  k,v=item.split('=');assert k in PLAN,k;plan[k]=float(v)
 n=args.n;side=np.arange(n)%2
 c,q,ph=driveout.starts(n,args.seed,args.origin,args.spread,1.,side)
 rows=[];saved=set();decisions=0
 for k in range(0,n,args.batch):
  sl=slice(k,min(n,k+args.batch))
  b,used=circuit.run(c[sl],q[sl],ph[sl],nets,args.hold,args.limit,args.iterations,args.corrections,args.threads,**plan)
  assert used==plan
  proof(b,nets,plan)
  sol=solve(b,args.threads);hold=args.hold
  decisions+=b['state'].shape[0]*(b['state'].shape[1]-1-hold)
  for j,z in enumerate(sol):
   f=episode(b,j);r=judge(f,z,int(side[k+j]));rows.append(dict(index=k+j,side=int(side[k+j]),**r))
   for label,want in (('first',k+j==0),('pass',r['clean']),('miss',not r['clean']),('trial-%02d'%(k+j),k+j in args.keep)):
    if want and label not in saved:
     saved.add(label);write(dest/(label+'.npz'),b,j,index=k+j,side=side[k+j],plan=json.dumps(plan),nets=json.dumps(nets))
  print(k+len(sol),'of',n,'clean',sum(r['clean'] for r in rows),flush=True)
  del sol,b
 with (dest/'trials.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 counts={k:sum(r[k] for r in rows) for k in 'clean start sprint box finish lane fell'.split()}
 means={}
 for k in rows[0]:
  x=[r[k] for r in rows if isinstance(r[k],(int,float)) and r[k] is not None]
  if k not in counts and k not in ('index','side') and x:means[k]=dict(mean=float(np.mean(x)),min=float(min(x)),max=float(max(x)),n=len(x))
 stages={}
 for r in rows:
  if r['fall_stage']:stages[r['fall_stage']]=stages.get(r['fall_stage'],0)+1
 out=dict(name=args.name,n=n,seed=args.seed,geometry=HULL,settings=[30,120,args.iterations,args.corrections],hold=args.hold,
  origin=args.origin,spread=args.spread,plan=plan,nets=nets,counts=counts,falls_by_stage=stages,values=means,
  box_m=BOX,line_m=LINE,lane_half_m=EDGE,sprint_mps=PACE,
  sha256={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in nets.items()},
  starts_sha256=hashlib.sha256(c.tobytes()+q.tobytes()+ph.tobytes()).hexdigest(),
  decisions_checked=int(decisions),commands_checked=int(decisions)*21,solver_steps_checked=int(decisions+n*args.hold)*4)
 (dest/'report.json').write_text(json.dumps(out,indent=2)+'\n')
 print(args.name,counts,stages)
 print(' '.join('%s %.2f'%(k,means[k]['mean']) for k in 'peak_mps brake_at_m entry_mps slow_mps2 stop_at_m brake_m finish_s total_s end_yaw_deg turn_side_m'.split() if k in means))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name')
 for k,v in dict(n=12,seed=7311,batch=12,threads=6,iterations=224,corrections=22,hold=21,limit=75.,origin=5.95,spread=.34).items():
  p.add_argument('--'+k,type=type(v),default=v)
 for k,v in NETS.items():p.add_argument('--'+k,default=v)
 p.add_argument('--set',nargs='*',default=[],help='plan settings such as box=11.5')
 p.add_argument('--keep',nargs='*',type=int,default=[],help='trials to save whole, by index')
 test(p.parse_args())
