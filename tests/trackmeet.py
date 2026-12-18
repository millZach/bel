"""Standing start and over-ground speed tests in the unchanged armored robot.
Score fixed-duration speed trials separately from clean 100 m finishes.
"""
import argparse,json,csv,hashlib
import numpy as np
from pathlib import Path
import sprint,dash,rollout,tempo
from course import scan
from air import *
from race import verify,ranges
from verify_batch import solve
from replay import repeat
from rhythm import analyze,print_stats

def gate(dist,threshold,hz=120):
 idx=np.flatnonzero(dist>=threshold)
 if len(idx)==0:return None
 n=int(idx[0])
 if n==0:return 0.
 return float((n-1+(threshold-dist[n-1])/max(.000001,dist[n]-dist[n-1]))/hz)
def lane(f,z,finish=False,t0=4.,line=100.):
 # Measure forward displacement of the actual center of mass. No treadmill.
 dist=com(z)[0,1]-com(z)[:,1]
 n=len(z);a=round(120*t0);time=gate(dist,line)
 end=n-1 if time is None or not finish else int(np.ceil(time*120.))
 end=min(n-1,end)
 sec=(end-a)/120.;assert sec>1.
 m=verify(f,z)
 clip=z[:end+1]
 post=z[a:end+1]
 contacts=post[:,[4,9],13].copy()>.5
 other=clip[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 air=(post[:,:,13].max(1)==0)&(post[:,[4,9],14:16].min((1,2))>.005)
 flights=[b-k for k,b in ranges(air) if b-k>=6]
 strikes=[];slips=[]
 for side in range(2):
  j=4+5*side
  for u,v in ranges(~contacts[:,side]):
   if u==0 or v+4>=len(post) or v-u<12 or not contacts[v:v+4,side].all():continue
   if post[u:v,j,14:16].min(1).max()<.025 or post[u-1,j,1]-post[v,j,1]<.12:continue
   strikes.append((v,side))
  for u,v in ranges(contacts[:,side]):
   if v-u<6:continue
   hold=post[u:v,j,14:16].max(1)<.01
   if hold.sum()>=4:
    p=post[u:v,j,:2][hold];slips.append(float(np.linalg.norm(p[0]-p[-1])))
 steps=[]
 for q in sorted(strikes):
  if not steps or q[1]!=steps[-1][1]:steps.append(q)
 start=int(a//4);last=int(end//4)+1
 slips30=f['info'][start:last,8:10][f['state'][start:last,[4,9],13]>.5]
 slip=float(np.median(slips30)) if len(slips30) else 10.
 trust=bool(not other.any() and clip[:,0,2].min()>.70 and up(clip[:,1]).min()>.52 and m['worst_excess_Nm']<.02)
 speed=float((dist[end]-dist[a])/sec)
 # All criteria apply to the entire interval, including the final two seconds.
 tail=any(s>len(post)-180 for s,k in steps) and any(v>len(post)-180 for v in np.flatnonzero(air))
 passed=bool(trust and speed>=1.85 and len(steps)>=int(2.25*sec)
   and len(flights)>=max(3,int(1.25*sec)) and air.mean()>.095 and slip<.20 and tail and (not finish or time is not None))
 x=float(abs(clip[-1,0,0]));peak=float(np.abs(clip[:,0,0]).max())
 q=dict(passed=int(passed),upright=int(trust),speed_mps=speed,mph=speed*2.236936292,
   time100_s=time,time20_s=gate(dist,20.),time50_s=gate(dist,50.),distance=float(dist[end]),
   peak_1s_mps=float((dist[120:end+1]-dist[:end-119]).max()),last_1s_mps=float(dist[end]-dist[end-120]),
   sidestep=x,peak_lateral_m=peak,air_share=float(air.mean()),mean_air_s=float(np.mean(flights)/120.)if flights else 0.,
   flights=len(flights),strides=len(steps),cadence_hz=len(steps)/sec,clearance_m=float(post[:,[4,9],14:16].min((1,2)).max()),
   toe_slip_mps=slip,flat_slip_m=float(np.median(slips))if slips else None,
   joint_error_mm=m['worst_gap_mm'],motor_fraction=m['peak_motor_fraction'],nonboot_contacts=int(other.sum()),
   deepest_sole_mm=max(0.,-float(clip[:,[4,9],14:16].min())*1000.),
   hip_pitch_near_cap=float((np.abs(post[:,[2,7],16])>=(.98*TORQUE[[3,12]]*f['config'][1])).mean()),
   elbow_deg=m['elbow_bend_deg'],tilt_deg=m['forward_lean_deg'],swing_deg=m['shoulder_range_deg'],
   passed_30=sprint.assess(f)['success'],passed_120=int(m['passed_120']),identical=True)
 return q
class Guide:
 """Optional heading request to center the runner on a lane. Feedback
 changes the reference frame of the sensors. The physical root stays free."""
 def __init__(self,coefficient,reader=scan):
  self.gain=coefficient;self.request=[];self.reader=reader
 def __call__(self,z,last,v,ph,angle,*other):
  dx=z[:,0,0];vx=(z[:,:,7]*MASS).sum(1)/MASS.sum()
  command=np.clip(-self.gain*(dx+.32*vx),-.138,.138).astype('f')
  self.request.append(command.copy())
  return self.reader(z,last,v,ph,command)
def check_requests(actor,b,demand,servo,reader,guide_reader,gain,timing):
 # Recompute every input, filtered request and clock from the measured
 # state and speed demand. Use the original batch shape for exact BLAS sums.
 assert not b['mode'].any() and not b['impulse'].any()
 assert np.array_equal(b['desired'][:,0],rest(len(b['state'])))
 assert np.array_equal(b['phase0'],b['clock'][:,0])
 assert np.array_equal(b['pace'][:,1:],demand.T)
 for i,v in enumerate(demand):
  z=b['state'][:,i];last=b['desired'][:,i];phase=b['clock'][:,i]
  heading=b['bearing'][:,i+1]
  if gain:
   vx=(z[:,:,7]*MASS).sum(1)/MASS.sum()
   expected=np.clip(-gain*(z[:,0,0]+.32*vx),-.138,.138).astype('f')
   assert np.array_equal(heading,expected)
   obs,_=guide_reader(z,last,v,phase,heading)
  else:
   assert not heading.any()
   obs,_=reader(z,last,v,phase,heading)
  raw=actor.call(obs)
  assert np.array_equal(raw,b['raw'][:,i+1]),i
  assert np.array_equal(servo(last,raw),b['desired'][:,i+1]),i
  assert np.array_equal(phase+np.float32(2*np.pi/30.)*timing(v),b['clock'][:,i+1]),i

def test(model,name,speeds,n,seed,seconds,acc,threads,style,rate,finish,t0,variation,batch,guide,iterations=16,corrections=5,proof=False):
 d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
 actor=load(model)
 assert HULL in ('outer','landing','cast')
 results=dict(model=model,style=style,speeds=speeds,n=n,seed=seed,seconds=seconds,acc=acc,rate=rate,
              variation=variation,iterations=iterations,corrections=corrections,geometry=HULL,guide=guide,finish=finish,t0=t0,measure='120 Hz independent simulation',tests={})
 reader=dash.observe;guide_reader=scan
 if style=='dash':
  servo=sprint.cmd;clock=dash.freq
 elif style=='sprint':
  servo=sprint.cmd;clock=sprint.freq
 elif style=='stride':
  import stride
  servo=stride.servo;clock=stride.freq
 else:
  import importlib
  v=importlib.import_module(style);servo=v.servo;clock=v.freq
  if style in ('relay','velocity','driveout','capacity'):reader=v.observe;guide_reader=reader
 c,s,phase=conditions(n,seed,variation=variation)
 results.update(model_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),batch=batch,
                actor_parameters=sum(x.size for x in actor.p),
                starts_sha256=hashlib.sha256(c.tobytes()+phase.tobytes()).hexdigest(),
                controller_checked=proof)
 def timing(v):return clock(v)*rate
 for speed in speeds:
  key=f'pace-{round(speed*100):03d}';rows=[];gait=[];best=-1e6;low=1e6
  for j in range(0,n,batch):
   cnt=min(batch,n-j)
   timeline=np.arange(round(seconds*30))/30.
   v=np.broadcast_to(np.minimum(speed,.61+np.maximum(0.,timeline-.38)*acc)[:,None],(len(timeline),cnt)).astype('f')
   controller=Guide(guide,guide_reader)if guide else reader
   b=dash.evaluate(actor,c[j:j+cnt],v,np.zeros_like(v),phase[j:j+cnt],threads,False,servo,controller,timing,iterations=iterations,corrections=corrections)
   if guide:b['bearing'][:,1:]=np.stack(controller.request,axis=1)
   if proof:check_requests(actor,b,v,servo,reader,guide_reader,guide,timing)
   z=solve(b,threads)
   for i in range(cnt):
    f=episode(b,i);rec=lane(f,z[i],finish,t0)
    rows.append(dict(id=i+j,**rec))
    q,_=analyze(z[i],t0,until=(rec['time100_s']if finish else None))
    if q:gait.append(dict(id=i+j,passed=rec['passed'],**q))
    def preserve(title):
     write(d/(key+'-'+title+'.npz'),b,i,slot=i+j,model=model,command_speed=speed,rate=rate,style=style,acc=acc,guide=guide)
    score=rec['speed_mps']+10.*rec['passed']-.04*rec['peak_lateral_m']
    if i+j==0:
     assert np.array_equal(repeat(f,True),z[i]);preserve('first')
    if score>best:best=score;preserve('best')
    if score<low:low=score;preserve('low')
   del z,b
  with (d/(key+'.csv')).open('w',newline='')as fp:
   w=csv.DictWriter(fp,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
  if gait:
   with (d/(key+'-gait.csv')).open('w',newline='')as fp:
    writer=csv.DictWriter(fp,fieldnames=gait[0].keys());writer.writeheader();writer.writerows(gait)
   print_stats([q for q in gait if q['passed']],key)
  valid=[i for i in rows if i['passed']]
  summary={k:sum(r[k]for r in rows)for k in ('passed','upright','passed_30','passed_120','identical')}
  if proof:summary['commands_checked']=n*round(seconds*30)*21
  summary['solver_steps_checked']=n*round(seconds*30)*4
  summary['in_lane']=sum(r['peak_lateral_m']<=.61 for r in valid)
  summary['valid']={}
  for k in rows[0]:
   a=[r[k]for r in valid if r[k] is not None]
   if not a or k in ('id','identical'):continue
   summary['valid'][k]=dict(mean=float(np.mean(a)),min=float(min(a)),max=float(max(a)),median=float(np.median(a)))
  summary['all_speed_mps']=float(np.mean([r['speed_mps']for r in rows]))
  summary['mean_slip']=float(np.mean([r['toe_slip_mps']for r in rows]))
  summary['mean_flight_share']=float(np.mean([r['air_share']for r in rows]))
  summary['mean_elbow']=float(np.mean([r['elbow_deg']for r in rows]))
  summary['mean_lean']=float(np.mean([r['tilt_deg']for r in rows]))
  results['tests'][key]=summary
  avg=summary['valid'].get('speed_mps',{}).get('mean',0.)
  print(key,summary['passed'],'of',n,'upright',summary['upright'],'mean',round(avg,3),'m/s',round(avg*2.23694,2),'mph',
   'all',round(summary['all_speed_mps'],2),'slip',round(summary['mean_slip'],3),'flight',round(summary['mean_flight_share'],3),
   'elbow',round(summary['mean_elbow'],1),'lean',round(summary['mean_lean'],1),'30Hz',summary['passed_30'],'lane',summary['in_lane'],
   '100 m',round(summary['valid'].get('time100_s',{}).get('mean',0.),2),'s',flush=True)
  (d/'report.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('model');p.add_argument('name')
 p.add_argument('--proof',action='store_true')
 p.add_argument('--guide',type=float,default=0.)
 p.add_argument('--n',type=int,default=48);p.add_argument('--seed',type=int,default=937591)
 p.add_argument('--seconds',type=float,default=14.);p.add_argument('--speeds',nargs='+',type=float,default=[2.45,2.85,3.25,3.65,4.05])
 p.add_argument('--acc',type=float,default=1.18);p.add_argument('--style',default='dash')
 p.add_argument('--rate',type=float,default=1.);p.add_argument('--finish',action='store_true')
 p.add_argument('--threads',type=int,default=5);p.add_argument('--t0',type=float,default=4.)
 p.add_argument('--iterations',type=int,default=16);p.add_argument('--corrections',type=int,default=5)
 p.add_argument('--variation',type=float,default=1.);p.add_argument('--batch',type=int,default=24)
 test(**vars(p.parse_args()))
