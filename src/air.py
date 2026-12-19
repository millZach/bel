"""A learned residual skill for a free-base robot.

The original balance actor receives every sensor sample. A second network adds
a transient action using a phase input and feedback. Its weights are optimized
by running complete physical attempts. There is no animation, pose target,
root actuator, jump impulse or mid-attempt reset.
"""
from pathlib import Path
import numpy as np
from env import *
from learning import load
from rollout import conditions,episode,write
# Seven short-range synergies with symmetric left/right application. A shared
# bend channel lets exploration change leg length while keeping soles level.
def synergies():
 y=np.zeros((7,21),'f');y[0,0]=.61
 for j,t in ((3,1.),(12,-1.)):
  y[1,[j,j+3,j+4]]=[-.68,1.36,-.68]
  y[2,j]=.74;y[3,j+4]=.57
  y[4,j+6]=1.70;y[5,j+8]=1.13
  y[6,j+7]=t*.44
 return y
MIX=synergies()
# Upward speed of the centre of mass at the push of the jump onto the course's box: middle and spread over the course's bodies, m/s.
RISE=(1.264,.08)
def forward_lean(part):
 q=part[...,3:7];w,x,y,z=np.moveaxis(q,-1,0)
 return 2.*(w*x+y*z)
def backward(part):
 return np.arctan2(-forward_lean(part),up(part))
def clock(t,centers,width):
 # Radial basis hidden units. The centers define overlapping receptive
 # fields of elapsed time. All joint weights on them start at zero.
 return np.exp(-.5*((t-centers)/width)**2).astype('f')
def sensors(o,z,floor=0.):
 h=z[:,0,2]-floor;uc=o[:,11];lean=forward_lean(z[:,1])
 return np.tanh(np.stack((3.5*(h-1.05),.52*o[:,14],1.4*lean,
    .70*o[:,18],.74*o[:,13],1.1*(uc-1.),.55*(o[:,34]+o[:,43]),.68*(2.-o[:,95]-o[:,113])),1))
class Skill:
 def __init__(self,base,units=12,span=1.48,width=.086,feedback=.23,blend=.61,land=0,hold=.6,spin=0,catch=0,sight=0,heft=0):
  self.base=base;self.policy=load(base);self.dims=self.policy.dims
  self.units=units;self.span=span;self.width=width
  self.centers=np.linspace(.068,span,units,dtype='f');self.feedback=feedback;self.blend=blend
  # Optional landing units. Their clock starts at the touchdown the contact sensors report,
  # and the launch units stop there. With land=0 the skill is the original one.
  self.land=land;self.hold=hold;self.after=np.linspace(.034,hold,land,dtype='f')
  # Optional turn units. They respond to how far the trunk has turned since the boots left
  # the floor, so a fast or slow rotation can change when the body opens.
  assert land or not spin
  self.spin=spin;self.arc=np.linspace(.8,5.8,spin,dtype='f');self.reach=.5
  # Optional catch gains. The same eight sensors get a second set of weights that is only
  # active while the landing units are, so balance after touchdown is tuned apart from the launch.
  assert land or not catch
  self.catch=8 if catch else 0
  # Optional flight readings. Three signals that are live only in the air: how fast the trunk is turning,
  # how long until the ground, and how far the trunk will have turned by then. A launch that came out
  # strong or weak shows in them while there is still time to open or tuck.
  assert land or not sight
  self.sight=3 if sight else 0
  # Optional body reading. The fastest upward speed of the centre of mass in the jump before this skill shows
  # how strong the motors are for the weight they carry. It gets its own weights on the launch units, so the
  # launch can be shaped to the body. It is zero when no jump came before.
  assert land or not heft
  self.heft=units if heft else 0
  self.nc=units+land+spin+8+self.catch+self.sight+self.heft;self.ndim=7*self.nc
 def start(self,n):
  if not self.land:return None
  return dict(stood=np.zeros(n,bool),air=np.zeros(n,'i'),flown=np.zeros(n,bool),down=np.full(n,-1.,'f'),
    raw=None,turn=np.zeros((n,2),'f'),fly=np.zeros(n,bool),heft=np.zeros(n,'f'))
 def phase(self,z,t,f):
  # A touchdown is any floor contact after four or more decisions in a row with nothing
  # on the floor, once the boots have carried the body. It is detected once per attempt.
  boot=z[:,[4,9],13].max(1)>.5;touch=boot|(z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5)
  f['stood']|=boot
  f['air']=np.where(f['stood']&~touch,f['air']+1,0)
  f['flown']|=f['air']>=4
  f['down']=np.where(f['flown']&touch&(f['down']<0),np.float32(t),f['down'])
  on=f['down']>=0
  # One clock for the batch, or one per trial when each starts the skill at its own time.
  lead=clock(t,self.centers,self.width)[None,:] if np.ndim(t)==0 else clock(np.asarray(t,'f')[:,None],self.centers[None,:],self.width)
  p=[lead*(~on)[:,None],
    clock((t-f['down'])[:,None],self.after[None,:],self.width)*on[:,None]]
  if self.spin or self.sight:
   # Backward turn of pelvis and chest, added up between decisions while nothing is on the floor.
   raw=np.stack([backward(z[:,0]),backward(z[:,1])],1)
   flying=f['stood']&~touch&~on
   if f['raw'] is not None:f['turn']+=np.where(flying[:,None],np.angle(np.exp(1j*(raw-f['raw']))),0.).astype('f')
   f['raw']=raw;f['fly']=flying
   if self.spin:p.append(clock((.4*f['turn'][:,0]+.6*f['turn'][:,1])[:,None],self.arc[None,:],self.reach)*flying[:,None])
  caught=np.clip(p[1].sum(1),0.,1.)
  p=np.concatenate(p,1).astype('f')
  return p,np.clip(p.sum(1),0.,1.),caught
 def outlook(self,z,f,floor):
  # The backward turning rate of the trunk, the time a falling point takes to bring the centre of mass
  # to 0.81 m above the ground under the pelvis, and the turn the trunk will have made by then at this rate.
  # Each is centred and scaled to about one, and all three are zero unless the body is in the air.
  rate=-.5*(z[:,0,10]+z[:,1,10])
  body=com(z);v=np.einsum('bk,k->b',z[:,:,9],MASS)/MASS.sum()
  drop=np.maximum(0.,body[:,2]-floor-.81)
  tau=(v+np.sqrt(v*v+19.62*drop))/9.81
  turn=.4*f['turn'][:,0]+.6*f['turn'][:,1]
  s=np.stack([(rate-13.)/5.,(tau-.22)/.15,(turn+rate*tau-5.9)/.8],1)
  return (np.clip(s,-2.,2.)*f['fly'][:,None]).astype('f')
 def body(self,f):
  # Centred on the jump onto the course's box and scaled to about one.
  return np.where(f['heft']>0.,np.clip((f['heft']-RISE[0])/RISE[1],-2.5,2.5),0.).astype('f')
 def extend(self,weights,land=0,hold=.6,spin=0,catch=0,sight=0,heft=0):
  # The same skill with new landing units, turn units, catch gains, flight readings or a body reading. Their weights start at zero.
  assert (land or spin or catch or sight or heft) and not (land and self.land) and not (spin and self.spin) and not (catch and self.catch) and not (sight and self.sight) and not (heft and self.heft)
  w=np.asarray(weights).reshape(self.nc,7);a=self.units;b=a+self.land;c=b+self.spin;e=c+8;g=e+self.catch;i=g+self.sight
  grown=Skill(self.base,self.units,self.span,self.width,self.feedback,self.blend,self.land or land,
    self.hold if self.land else hold,self.spin or spin,self.catch or catch,self.sight or sight,self.heft or heft)
  rows=[w[:a],w[a:b] if self.land else np.zeros((land,7),w.dtype),w[b:c] if self.spin else np.zeros((spin,7),w.dtype),w[c:e],
    w[e:g] if self.catch else np.zeros((grown.catch,7),w.dtype),w[g:i] if self.sight else np.zeros((grown.sight,7),w.dtype),
    w[i:] if self.heft else np.zeros((grown.heft,7),w.dtype)]
  return grown,np.concatenate(rows).ravel()
 def act(self,z,last,t,weights,flight=None,ground=None):
  ob,_=sense(z,last,0.,0.);ob[:,1:3]=0.
  floor=0.
  if ground is not None:
   # On a course the heights are measured from the ground under the pelvis and under each boot.
   assert self.land
   floor=ground[:,0];ob[:,3]-=3.*floor;ob[:,27]-=floor
   for i,k in enumerate((91,109)):ob[:,k+2:k+4]=np.minimum(3.,(z[:,4+5*i,14:16]-ground[:,i+1,None])*12.)
   np.clip(ob,-5.,5.,out=ob)
  raw=self.policy.call(ob)
  if self.land:
   p,mag,caught=self.phase(z,t,flight);signal=sensors(ob,z,floor)
   stim=[p,signal*(self.feedback*mag)[:,None]]
   if self.catch:stim.append(signal*(self.feedback*caught)[:,None])
   if self.sight:stim.append(self.outlook(z,flight,floor))
   if self.heft:stim.append(p[:,:self.units]*self.body(flight)[:,None])
   stim=np.concatenate(stim,1)
  else:
   p=clock(t,self.centers,self.width)
   n=len(z);signal=sensors(ob,z);mag=np.clip(p.sum(),0.,1.)
   stim=np.concatenate([np.broadcast_to(p,(n,len(p))),signal*(self.feedback*mag)],1)
  y=np.einsum('bi,bij->bj',stim,weights)
  add=y@MIX
  # The unmodified original policy provides full stabilizing feedback in
  # stance and once the residual has decayed. Reduce its authority during
  # large departures from its trained walking range.
  state=np.clip((ob[:,11]-.65)*3.4,0.,1.)*(.5+.25*(ob[:,95]+ob[:,113]))
  amp=(.06+.94*state)*(1.-.87*mag)
  target=BASE+add+amp[:,None]*SCALE*np.clip(raw,-2.5,2.5)
  cmd=last+self.blend*(np.clip(target,LO,HI)-last)
  return cmd.astype('f'),y,ob
 def save(self,path,weights,**kw):
  import hashlib
  if self.land:kw=dict(kw,land=self.land,hold=self.hold)
  if self.spin:kw=dict(kw,spin=self.spin)
  if self.catch:kw=dict(kw,catch=1)
  if self.sight:kw=dict(kw,sight=1)
  if self.heft:kw=dict(kw,heft=1)
  np.savez_compressed(path,model=self.base,hash=hashlib.sha256(Path(self.base).read_bytes()).hexdigest(),
     weights=weights,units=self.units,span=self.span,width=self.width,feedback=self.feedback,blend=self.blend,**kw)
 @classmethod
 def read(cls,path):
  import hashlib
  with np.load(path)as s:
   assert hashlib.sha256(Path(str(s['model'])).read_bytes()).hexdigest()==str(s['hash'])
   more=(int(s['land']),float(s['hold']),int(s['spin']) if 'spin' in s.files else 0,int(s['catch']) if 'catch' in s.files else 0,
     int(s['sight']) if 'sight' in s.files else 0,int(s['heft']) if 'heft' in s.files else 0) if 'land' in s.files else ()
   a=cls(str(s['model']),int(s['units']),*[float(s[k])for k in ['span','width','feedback','blend']],*more)
   return a,s['weights'].copy()
def setups(n,rng,u):
 def r(v):return rng.uniform(-v*u,v*u,n)
 return config(n,friction=.93+r(.096),weight=1.+r(.035),strength=1.+r(.045),pitch=r(.021),roll=r(.018),yaw=r(.037),vx=r(.035),vy=r(.036))
def perform(b,policy,weights,c,h=90,detail=False):
 n=len(c);q=rest(n)
 wt=np.broadcast_to(np.asarray(weights,'f').reshape(-1,policy.nc,7),(n,policy.nc,7))
 z=b.reset(c,q);flight=policy.start(n)
 rec=np.empty((n,h+1,12,24),'f');rec[:,0]=z
 act=np.zeros((n,h+1,21),'f');act[:,0]=q
 if detail:
  drive=np.zeros((n,h+1,7),'f');obs=np.zeros((n,h+1,128),'f')
 for j in range(1,h+1):
  q,y,o=policy.act(z,q,(j-1)/30.,wt,flight)
  z=b.advance(q);rec[:,j]=z;act[:,j]=q
  if detail:drive[:,j]=y;obs[:,j]=o
 if not detail:return rec,act
 _,r=sense(rec.reshape(-1,12,24),act.reshape(-1,21),0.,0.)
 return dict(state=rec,desired=act,skill=drive,readings=obs,info=r.reshape(n,h+1,-1),
   impulse=np.zeros((n,h+1,3),'f'),mode=np.full((n,h+1),4,'i'),config=c.copy(),
   speed=np.zeros(n,'f'),settings=np.tile([30,b.hz,b.iterations,b.corrections],(n,1)),geometry=np.array([HULL]*n))
def longest(mask):
 # Longest true span in a time-by-trial mask. Include only time after a
 # real boot support, and count no detached contact frame as a landing.
 i=np.arange(mask.shape[1])
 run=np.where(mask,i[None,:]-np.maximum.accumulate(np.where(mask,-1,i[None,:]),axis=1),0)
 row=np.arange(len(mask));k=run.argmax(1);length=run[row,k]
 return np.maximum(0,k-length+1),np.minimum(k+1,len(i)-1),length
def evaluate(z,act,task='jump',phase=1.):
 n,T=z.shape[:2];span=np.arange(T)[None,:];row=np.arange(n)
 boot=z[:,:,[4,9],13].sum(2);other=z[:,:,[0,1,2,3,5,6,7,8,10,11],13].max(2)>.5
 touch=other|(boot>.5)
 # A takeoff can only start after the boots have supported the body.
 air=(~touch)&(np.maximum.accumulate(boot,axis=1)>.5)
 first,landing,frames=longest(air)
 leave=np.maximum(first-1,0)
 outside=(span>=first[:,None])&(span<landing[:,None])
 flying=(span>=leave[:,None])&(span<=landing[:,None])
 body=com(z)
 height=body[:,:,2]
 height_gain=height.max(1)-height[:,0]
 launch_speed=np.maximum(0.,np.max(np.sum(z[:,:,:,9]*MASS[None,None,:],axis=2)/MASS.sum(),axis=1))
 rise=height.max(1)-height[row,leave]
 hip=z[:,:,0,2];chest=z[:,:,1,2];ch_up=up(z[:,:,1]);hip_up=up(z[:,:,0])
 sole=z[:,:,[4,9],14:16].min(axis=(2,3))
 clear=np.max(np.where(flying,sole,-3.),axis=1)
 pitch=np.unwrap(backward(z[:,:,1]),axis=1);torso=np.unwrap(backward(z[:,:,0]),axis=1)
 rotation=.4*torso+.6*pitch
 theta=rotation[row,landing]-rotation[row,leave]
 vel=np.linalg.norm((z[:,:,:,7:10]*MASS[None,None,:,None]).sum(2)/MASS.sum(),axis=2)
 spin=np.linalg.norm(z[:,:,1,10:13],axis=2)
 horizontal=np.linalg.norm(body[:,:,:2]-body[:,0:1,:2],axis=2)
 good=(ch_up>.89)&(hip_up>.83)&(hip>.89)&(boot>0)&~other&(vel<.54)
 stable=(good[:,-15:]).all(1)
 peak_gap=z[:,:,:,22].max((1,2))
 effort=np.mean(np.diff(act,axis=1)**2,axis=(1,2))
 fell=other.any(1)
 landfeet=(boot[row,landing]>=1)&(~other[row,landing])&(frames>=3)
 # Smooth terminal objective reduces instability of ranking near success.
 torso_cost=1.-ch_up+.38*(1.-hip_up)
 dis=np.maximum(0.,1.046-hip)
 upright=np.exp(-3.*torso_cost-5.*dis*dis)
 restscore=upright*np.exp(-.65*vel**2-.087*spin**2)
 end=restscore[:,-14:].mean(1)
 finish=(.60*upright[:,-13:].mean(1)+.55*end+.22*good[:,-13:].mean(1)+.26*stable)
 survival=(np.cumsum(other,axis=1)==0).mean(1)
 risk=47*np.maximum(0.,peak_gap-.012)+.24*np.minimum(2.,np.std(z[:,:,[4,9],2],axis=2).max(1))
 risk+=.78*effort+.11*np.minimum(2.5,horizontal.max(1))
 landup=upright[row,landing];airtime=frames/30.
 if task=='jump':
  contact=np.max(np.abs(z[:,:,[4,9],2][:,:,0]-z[:,:,[4,9],2][:,:,1]),axis=1)
  score=5.*np.clip(height_gain,-.1,.74)+2.9*airtime+.56*launch_speed+1.44*np.clip(clear,0,.71)
  score+=.66*landfeet+.45*landup+.48*survival+(1.15+phase)*finish
  score-=risk+.22*contact+.36*np.minimum(2.,horizontal.max(1))+.44*fell
  success=(height_gain>.20)&(clear>.16)&(frames>=9)&landfeet&stable&(~fell)&(peak_gap<.02)
 elif task=='flip':
  at_launch=rotation[row,leave];at_land=rotation[row,landing]
  airborne=np.clip(theta,-1.,6.25)
  advance=np.clip(at_land,0.,6.28)
  inverted=np.maximum(0.,np.where(flying,-ch_up,0.).max(1))
  inverted_hip=np.maximum(0.,np.where(flying,-hip_up,0.).max(1))
  turning=np.clip((theta-2.7)/2.2,0.,1.)
  # Early selection needs backward angular momentum at takeoff. Only
  # reward orientation changes while completely clear of the floor.
  spin_rate=np.clip(-z[row,first,0,10],-3.,12.)
  ext=np.clip(hip[row,landing]-.21,0.,.86)
  score=2.05*airborne+.68*advance+.22*inverted+.24*inverted_hip
  score+=1.35*np.minimum(.53,height_gain)+2.35*airtime+.18*launch_speed+.081*spin_rate
  score-=3.*np.maximum(0.,at_launch-.93)+1.3*np.maximum(0.,-.20-at_launch)
  score-=.75*np.maximum(0.,at_land-6.54)
  score+=turning*(1.15*landfeet+1.1*ext+.55*landup+.35*survival+(1.4+phase)*finish-.60*fell)
  early=(other&(span<first[:,None])).any(1)
  score-=risk+2.52*early
  success=(frames>=9)&(theta>4.67)&(at_land>5.45)&(inverted>.85)&landfeet&stable&(~fell)&(peak_gap<.021)
 else:raise ValueError(task)
 return dict(score=score,success=success,stable=stable,body=fell,launch=first,land=landing,flight=airtime,rotation=theta,
   launch_angle=rotation[row,leave],land_angle=rotation[row,landing],height=height_gain,clearance=clear,feet=landfeet,
   gap=peak_gap,velocity=launch_speed,end=end,distance=horizontal[:,-1],heel_height=hip[row,landing])
