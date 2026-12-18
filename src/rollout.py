"""Replay policies and record every decision, target, impact and rigid transform.
One reset at the start. A fall never restarts the scene."""
from pathlib import Path
from env import *
from learning import load
from rise import rise_command,measure
def conditions(n,seed=17219,v=.65,low=None,high=None,variation=1.):
 rng=np.random.default_rng(seed)
 def r(x):return rng.uniform(-x*variation,x*variation,n)
 c=config(n,friction=.91+r(.14),weight=1+r(.05),strength=1+r(.06),
  pitch=r(.021),roll=r(.022),yaw=r(.033),vx=r(.045),vy=r(.04))
 speed=np.full(n,v,'f') if low is None else rng.uniform(low,high,n).astype('f')
 phase=rng.uniform(0,2*np.pi,n).astype('f')
 return c,speed,phase
def simulate(path,c,speed,phase,seconds=8.,threads=3,seed=381,noise=0.,push=None,iteration=16,correction=5,hz=120,
             recovery=None,back=None,stop=False,initial=None,delay=9,stable=12,headon=0.,method='rise',wait_blend=0.,neural=False,back_method=None):
 n=len(c);frames=int(round(seconds*30));rng=np.random.default_rng(seed)
 if isinstance(path,(str,Path)):
  policy=load(path) if path!='hold' else None
 else:policy=path
 if neural:
  if not hasattr(policy,'store_spikes') or recovery is not None or np.any(noise):raise ValueError('Only the direct spiking policy can supply a trace')
  policy.retain=True
 rise=(load(recovery) if isinstance(recovery,(str,Path)) else recovery)
 riseback=(load(back) if isinstance(back,(str,Path)) else back)
 from importlib import import_module
 controller=import_module(method) if rise is not None and method!='rise' else None
 alternate=import_module(back_method) if riseback is not None and back_method and back_method!='rise' else controller
 if back_method=='rise':alternate=None
 target=rest(n) if initial is None else initial.copy()
 walk_phase=phase.copy();fallphase=np.zeros(n,'f')
 step=2*np.pi/30*(.69+.27*speed)
 if push is None:push={}
 settle=np.zeros(n,np.int32);fallen=np.zeros(n,np.int32)
 mode=np.zeros(n,np.int32);wait=np.zeros(n,np.int32);phase0=phase.copy()
 data={};time_index=0
 def save(**r):
  for k,v in r.items():
   if k not in data:data[k]=np.empty((frames+1,*v.shape),dtype=v.dtype)
   data[k][time_index]=v
 with Batch(n,threads=threads,iterations=iteration,corrections=correction,hz=hz)as b:
  z=b.reset(c,target)
  obs,aux=sense(z,target,speed,walk_phase)
  save(state=z,desired=target,info=aux,clock=walk_phase,mode=mode,impulse=np.zeros((n,3),'f'),raw=np.zeros_like(target))
  if neural:
   blank=np.zeros((n,2,len(policy.ids)),'uint8')
   save(spikes=blank,drive=blank.astype('f'),readings=obs)
  for t in range(frames):
   time_index=t+1
   # Select on physical contact only. Holding the prevailing command after
   # contact until the impact settles does not change position or velocity.
   if rise is not None:
    impact=(z[:,0,13]+z[:,1,13]>.5)
    new=(mode==0)&impact
    mode[new]=1;wait[new]=0
    wait[mode==1]+=1
    start=(mode==1)&(wait>delay)
    fallphase[start]=headon
    mode[start]=2
    if riseback is not None:
     w,x,y,v=z[:,1,3:7].T
     mode[start&((w*x+y*v)<0)]=3
    reset=(mode>=2)&(settle>=stable)
    if not stop:
     mode[reset]=0;settle[reset]=0
     walk_phase[reset]=phase0[reset];fallen[reset]+=1
   use=mode==0
   kph=np.where(use,walk_phase,fallphase)
   obs,aux=sense(z,target,np.where(use,speed,0.),kph)
   act=np.zeros((n,21),'f')
   if policy is not None and use.any():act[use]=policy.call(obs[use])
   if neural:save(spikes=policy.counts,drive=policy.drive,readings=obs)
   if np.any(noise):act+=noise*rng.standard_normal(act.shape,dtype='f')
   want=command(target,act)
   if rise is not None:
    want[mode==1]=target[mode==1]+wait_blend*(BASE-target[mode==1])
    for key,net in ((2,rise),(3,riseback)):
     rising=mode==key
     if net is not None and rising.any():
      rule=controller if key==2 else alternate
      if rule is not None:
       inp,_=rule.observe(z[rising],target[rising]);act[rising]=net.call(inp)
       want[rising]=rule.rate_command(target[rising],act[rising])
      else:
       act[rising]=net.call(obs[rising])
       want[rising]=rise_command(target[rising],act[rising])
   target=want
   impulse=np.zeros((n,3),'f')
   if t in push:impulse[:]=push[t]
   z=b.advance(target,impulse,ticks=hz//30)
   walk_phase[use]+=step[use];fallphase[~use]+=np.float32(2*np.pi/(30*1.35))
   ph=np.where(use,walk_phase,fallphase)
   obs,aux=sense(z,target,np.where(use,speed,0.),ph)
   if rise is not None:
    if controller is not None:
     inp,_=controller.observe(z,target);ok=controller.judge(z,inp,aux)[3]
    else:ok=measure(z,obs,aux)[3]
    if alternate is not controller and np.any(mode==3):
     if alternate is None:second=measure(z,obs,aux)[3]
     else:
      inp,_=alternate.observe(z,target);second=alternate.judge(z,inp,aux)[3]
     ok=np.where(mode==3,second,ok)
    settle=np.where(ok&(mode>=2),settle+1,0)
   save(state=z,info=aux,desired=target,clock=ph,mode=mode,impulse=impulse,raw=act)
 for k in list(data):data[k]=np.swapaxes(data[k],0,1)
 data.update(geometry=np.array([HULL]*n),config=c.copy(),phase0=phase0,speed=speed.copy(),settings=np.tile([30,hz,iteration,correction],(n,1)))
 return data
def episode(batch,i):
 return {k:v[i] for k,v in batch.items()}
def write(p,b,i,**kw):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(p,**episode(b,i),**kw)
def footfalls(r,min_air=3,min_z=.018,min_step=.085):
 z=r['state'];v=r['info'];touch=z[:,[4,9],13]>.5
 out=[];held=[];last=[0,0]
 for i in (0,1):
  contact=touch[:,i];idx=4+i*5
  jumps=np.diff(contact.astype(int))
  ons=np.flatnonzero(jumps==1)+1;offs=np.flatnonzero(jumps==-1)+1
  if contact[0]:ons=np.r_[0,ons]
  if contact[-1]:offs=np.r_[offs,len(contact)]
  prev=None
  for a,b in zip(ons,offs):
   if b-a<2:continue
   if prev is not None and a-prev>=min_air:
    high=v[prev:a,10+i].max()
    advance=z[prev-1,idx,1]-z[a,idx,1]
    if high>=min_z and advance>=min_step:
     out.append((int(a),int(i),int(prev),float(high),float(advance)))
   prev=b
   both=(z[a:b,idx,14:16].max(1)<.006)&(z[a:b,idx,14:16].min(1)>-.012)
   if both.sum()>3:
    xy=z[a:b,idx,:2][both]
    held.append(float(np.linalg.norm(xy[-1]-xy[0])))
 out.sort()
 alt=[]
 for k in out:
  if not alt or k[1]!=alt[-1][1]:alt.append(k)
 return alt,held
def metrics(r):
 z=r['state'];v=r['info'];n=len(z);s=(n-1)/30.
 # Whole-body and torso fall indicators are reported independently.
 events,held=footfalls(r)
 bad=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 prone=z[:,[0,1],13].max(1)>.5
 upright=(z[:,0,2]>.86)&(up(z[:,0])>.72)&(up(z[:,1])>.70)&(~bad)
 hit=np.flatnonzero(prone)
 distance=float(z[0,0,1]-z[-1,0,1])
 lat=float(abs(z[-1,0,0]))
 slips=v[:,8:10][z[:,[4,9],13]>.5]
 after=0.;standup=0.;regain=0.
 switch=np.flatnonzero((r['mode'][1:]==0)&(r['mode'][:-1]>=2))+1
 if len(hit):
  stable=np.convolve(upright[hit[0]:].astype(int),np.ones(15),mode='valid')
  at=np.flatnonzero(stable==15)
  if len(at):standup=float(at[0]/30)
  if len(switch):
   after=float(z[switch[0],0,1]-z[-1,0,1]);regain=float((switch[0]-hit[0])/30)
 success=not bad.any() and upright[-15:].all() and distance>.62*s*r['speed'] and lat<.75 and len(events)>=int(s*1.22)
 return dict(success=int(success),metres=distance,lateral=lat,velocity=distance/s,
   steps=len(events),mean_swing=np.mean([x[3]for x in events]) if events else 0.,
   stance_drift=np.median(held) if held else 0.,contact_speed=np.median(slips) if len(slips) else 0.,
   min_hip=float(z[:,0,2].min()),max_pivot_gap=float(v[:,16].max()),min_sole=float(v[:,10:12].min()),
   other=int(bad.any()),hit=int(prone.any()),hit_s=float(hit[0]/30) if len(hit) else -1.,
   rose_s=standup,resume_s=regain,after=after,finish=int(upright[-15:].all()),
   recovered=int(len(hit)>0 and upright[-15:].all() and len(switch)>0 and after>.75 and not prone[switch[0]:].any()),
   resets=0)
