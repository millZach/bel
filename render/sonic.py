"""Original 48 kHz stereo score, ground contacts and actuator foley.

The only inputs are edit decisions and recorded physical states. Oscillators,
noise, resonant filters and a short synthesized room produce the soundtrack.
No external samples. Event locations include edit frames and onset times.
"""
from pathlib import Path
from functools import lru_cache
import math,sys,json,hashlib,os,argparse
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from mux import verify,digest
SR=48000;FPS=30;D=SR//FPS;PI=math.pi
def note(k):return 440.*2.**((k-69.)/12.)
@lru_cache(maxsize=36)
def time(t):return np.arange(round(SR*t))/SR
def clean(src,low,high):
 if not low:b,a=signal.butter(2,high,'low',fs=SR)
 elif not high:b,a=signal.butter(2,low,'high',fs=SR)
 else:b,a=signal.butter(2,[low,high],'band',fs=SR)
 return signal.lfilter(b,a,src)
def rms(x):return math.sqrt(float(np.mean(x*x))+1.e-17)
def attack(t,a):return np.minimum(1.,t/a)**1.4
def normalize(x):return x/max(.00001,rms(x))
def expenv(t,a,r):return attack(t,a)*np.exp(-t/r)
def fade(x,start,end):
 u=np.clip((x-start)/(end-start),0.,1.);return u*u*(3.-2.*u)
def now(path):
 p=Path(path)
 return p if p.suffix=='.npz'else Path('takes')/(path+'.npz')
@lru_cache(maxsize=18)
def take(path):
 with np.load(now(path))as f:
  return {k:f[k]for k in ('state','impulse','desired','mode')if k in f}
class Score:
 def __init__(self,frames,kind,seed):
  self.frames=frames;self.kind=kind;self.seed=seed;self.rng=np.random.default_rng(seed)
  self.n=len(frames)*D;self.duration=self.n/SR
  self.fx=np.zeros((self.n,2),'f');self.music=np.zeros_like(self.fx)
  self.events=[];self.loaded=set();self.blows=[]
 def add(self,x,start,level,pan=0.,bed=False):
  i=int(round(start*SR));a=max(0,i);b=min(self.n,i+len(x))
  if b<=a:return
  v=np.asarray(x[a-i:b-i],'f')*level
  to=self.music if bed else self.fx
  if v.ndim==2:to[a:b]+=v
  else:
   to[a:b,0]+=math.sqrt(.5*(1.-pan))*v
   to[a:b,1]+=math.sqrt(.5*(1.+pan))*v
 def noise(self,t,lo,hi):return normalize(clean(self.rng.standard_normal(len(t)),lo,hi))
 def ring(self,start,f0,amp,pan,release=.20,soft=.003,bed=False):
  t=time(round(release*6.5,3))
  a=t*(2.*PI*f0)
  x=(np.sin(a+.01*np.sin(5.*t))+.32*np.sin(a*2.006)*np.exp(-t/release)+.11*np.sin(a*4.017)*np.exp(-t*2./release))
  self.add(x*expenv(t,soft,release),start,amp,pan,bed)
 def strike(self,t0,intensity,pan,kind):
  heavy=kind in ('impact','shove','landing')
  t=time(.93 if heavy else .52);gain=intensity
  rate=self.rng.uniform(.91,1.09)
  f0={'impact':49.,'shove':59.,'hand':132.,'landing':55.}.get(kind,88.)*rate
  # Soft initial pressure, a short filtered air transient, then metal
  # housing resonances. The low note is tuned separately from the music.
  envelope=expenv(t,.0017,.105 if heavy else .052)
  kick=np.sin(2.*PI*(f0*t+1.78*(1.-np.exp(-84.*t))))*envelope
  low=self.noise(t,72,215)*expenv(t,.0019,.082 if heavy else .046)
  click=self.noise(t,680,5100)*expenv(t,.00055,.014)
  tail=self.noise(t,265,1450)*expenv(t,.005,.085)
  x=.85*kick+.20*low+.105*click+.041*tail
  self.add(x,t0-.001,gain,pan)
  for j,(f,g,r) in enumerate([(238.,.126,.068),(593.,.066,.072),(1212.,.024,.066),(2820.,.013,.032)]):
   self.ring(t0+.0026*j,f*rate*(.77 if heavy else 1.),g*gain,pan,r,.0016)
  if kind in ('foot','hand'):
   self.add(click,t0+.026*rate,.032*gain,pan+.03)
  if heavy:
   self.add(self.noise(t,105,660)*expenv(t,.018,.143),t0+.004,.13*gain,pan)
   self.ring(t0+.013,97.*rate,.183*gain,pan,.145,.009)
 def log(self,i,kind,level,source,index,part=None):
  self.events.append(dict(frame=i,time_s=round(i/FPS,6),event=kind,level=round(float(level),4),source=source,index=int(index),body=part))
 def physical(self):
  speeds=[];loads=[];pan=[];drive=[];last={};last_shove=-999
  previous=None;old_tag=None;old_tick=None;where=-1
  for i,row in enumerate(self.frames):
   t0=i/FPS;src=row.get('source');at=int(row.get('index',0));j=i+1
   if src is None or row.get('training_grid'):
    speeds.append(.06);loads.append(0.);pan.append(0.);drive.append(.075);previous=None;continue
   q=take(src);self.loaded.add(str(now(src)));z=q['state'][at]
   step=row.get('rate',1)if row.get('physical_hz',30)==120 else 1
   if row.get('physical_hz')==120 and previous and previous[0]==src and 1<=at-previous[1]<=4:
    step=at-previous[1]
   prev=q['state'][max(0,at-step)]
   tag=row.get('tag') or row.get('scene') or self.kind
   held=row.get('hold',False)or (src,at)==previous
   p=float(np.clip(row.get('pan',.06),-.6,.6))
   vel=float(np.sqrt(np.mean(np.sum(z[:,10:13]**2,1))))
   impulse=q['impulse'][at] if 'impulse'in q else np.zeros(3)
   load=float(np.sqrt(np.mean(z[1:12,16:19]**2)))
   cool=.0 if held else 1.
   speeds.append(min(1.,vel/5.)*cool);loads.append(min(1.,load/79.)*cool);pan.append(p)
   drive.append(min(1.,.92*np.linalg.norm(z[0,7:9])/4.+.12)*cool)
   if not held:
    if at>0 and np.linalg.norm(impulse)>.1 and i-last_shove>3:
     level=.48+.61*min(1.,np.linalg.norm(impulse)/96.)
     self.strike(t0,level,-.22,'shove');self.log(i,'shove',level,src,at);last_shove=i
    changed=(z[:,13]>.5)&(prev[:,13]<.5) if at>0 else np.zeros(len(z),bool)
    if changed.any():
     # Merge both feet of one landing. A little contact chatter is
     # visible in solver data. Do not give it extra footsteps.
     for part in (1,0,4,9,6,11,3,8,2,7,5,10):
      if not changed[part]:continue
      hit=at;t_hit=t0
      if step>1:
       # The 120 Hz trial contains the actual onset within a video frame.
       while hit>max(0,at-step+1) and q['state'][hit-1,part,13]>.5:hit-=1
       t_hit-=(at-hit)/(step*FPS)
      incoming=q['state'][max(0,hit-1)]
      v=max(0.,-float(incoming[part,9]))
      foot=part in (4,9);body=part in(0,1)
      key='body' if body else part
      down=part in (1,0,2,3,4,5,6)
      pos=np.clip(p+(.0 if body else (-.18 if down else .18)),-.78,.78)
      if i-last.get(key,-999)<(5 if foot else 7):continue
      if foot:
       if np.max(q['state'][max(0,at-4*step):at,part,14:16])<.012 and v<.28:continue
       if i-last.get('landing',-999)<3:continue
       hard=float(-incoming[0,9])>1.6 and v>1.4
       label='landing' if hard else 'foot'
       g=min(.72,.128+.11*v+.036*drive[-1]) if not hard else min(1.05,.57+.12*v)
       if hard:last['landing']=i
      elif body:
       if v<.25:continue
       label='impact';g=.32+.70*min(1.,v/3.)
      else:
       if v<.5 or i-last.get('body',-999)<2:continue
       label='hand' if part in (6,11)else 'limb';g=min(.34,.044+.068*v)
      self.strike(t_hit,float(g),float(pos),label);last[key]=i
      self.log(i,label,g,src,hit,part)
      self.events[-1]['time_s']=round(t_hit,6)
   if held and row.get('detail')is not None and int(row['local'])==0:
    self.ring(t0,note([62,65,69,74][int(row['detail'])]),.108,.1,.257)
    self.log(i,'response',.108,src,at)
   if row.get('tick')is not None and row['tick']!=old_tick and row['tick']%6==0:
    self.ring(t0,note([69,74,72,77][(row['tick']//6)%4]),.039,-.26,.077)
   old_tick=row.get('tick')
   if old_tag!=tag:
    if i>0 and i-where>24 and tag not in ('walk','boots'):
     t=time(.71);whoosh=self.noise(t,120,1170)*np.exp(-((t-.281)/.124)**2)
     self.add(whoosh,t0-.26,.013)
    old_tag=tag;where=i
   previous=(src,at)
  self.actuators(speeds,loads,pan,drive)
 def curve(self,x,sigma=.96):
  return np.interp(np.arange(self.n)/D,np.arange(len(x)),gaussian_filter1d(np.asarray(x,'f'),sigma)).astype('f')
 def actuators(self,speeds,loads,pans,drives):
  velocity=self.curve(speeds);load=self.curve(loads);pan=self.curve(pans);motion=self.curve(drives)
  level=.65*velocity+.27*load+.08*motion
  # Powertrain movement follows measured angular speed and load.
  for i,(lo,hi,scalar) in enumerate([(76,304,.012),(530,3820,.0057)]):
   h=self.noise(np.empty(self.n,'f'),lo,hi)
   self.add(h*level,0.,scalar,-.175 if i else .15)
  f=142.+81.*velocity+33.*load+50.*motion
  ph=(2.*PI/SR)*np.cumsum(f,dtype='d')
  out=(np.sin(ph)+.30*np.sin(ph*2.016)+.18*np.sin(ph*5.02))
  x=.012*out*level
  self.add(np.stack((x*(.76-.24*pan),x*(.76+.24*pan)),axis=1),0.,1.)
  self.move=motion
 def chord(self,t0,duration,chord,intensity):
  chord=list(chord)
  for k,pitch in enumerate(chord):
   t=time(round(duration+.63,3))
   f=note(pitch)
   attack_time=.206 if k<=1 else .348
   env=fade(t,0.,attack_time)*(1.-fade(t,duration-.27,duration+.57))
   for j,side in enumerate((-1.,1.)):
    phi=self.rng.uniform(0.,2.*PI)
    a=t*2.*PI*f*(1.+(.0011+.00055*k)*side)+phi+.024*np.sin(2*PI*.51*t)
    tone=np.sin(a)+.19*np.sin(2.*a)+.045*np.sin(3.01*a)
    sound=tone*env*(.9+.10*np.sin(4.7*t+phi))
    self.add(sound,t0,k0[k]*intensity,side*.76,True)
 def music_bed(self):
  title=self.kind
  fragment={'original':.45,'flywire':.445,'learning':.512,'athletic':.375,'sprint':.39}.get(title,.47)
  t0=.0;end=self.duration
  changes=[[38,45,53,60,64],[34,41,50,57,62],[41,48,53,60,69],[36,43,52,60,62]]
  # The final harmony is always a resolution with a complete release.
  final=end-min(2.7,end*.225)
  bar=fragment*4;j=0
  while t0<final-.5:
   chord=changes[j%len(changes)]
   duration=min(bar,final-t0)
   if final-t0-duration<.5:duration=final-t0
   self.chord(t0,duration,chord,.82)
   t0+=duration;j+=1
  self.chord(final,max(.67,end-final-.79),[38,45,53,60,62],.84)
  # Accents keep a separate rhythm from the real foot falls.
  motif=[[69,72,76,74,81],[69,74,77,76,74],[72,76,81,76,79],[67,74,76,72,67]]
  for i in range(int(final/fragment)+1):
   start=i*fragment+.11
   if start>final-.22:break
   idx=i//4%4;j=i%4
   bass=changes[idx][0]-12
   strength=float(self.move[min(len(self.move)-1,round(start*SR))])
   if j in(0,2) or(self.kind in ('athletic','sprint')and i%2):
    t=time(.79)
    swell=np.sin(2.*PI*(note(bass)*t+.30*np.sin(2.*PI*2.3*t)))
    self.add(swell*expenv(t,.013,.127),start,.081 if j==0 else .055,0.,True)
   lead=motif[idx][j];space=.41 if j%2 else -.43
   if j!=2 or title in('athletic','sprint'):
    self.ring(start, note(lead-12),.044 if j==0 else .023,space,.32 if j==0 else .218,.019,True)
   if j==3 and i%8==7:
    self.ring(start+fragment*.5,note(motif[idx][-1]-12),.031,-space,.18,.013,True)
   if self.kind in ('athletic','sprint','learning'):
    t=time(.096);tick=self.noise(t,1740,5100)*expenv(t,.005,.018)
    self.add(tick,start+fragment*.75,.006+.009*strength,.49,True)
    if j==0:
     t=time(.35);kick=np.sin(2.*PI*(53.*t+.31*(1.-np.exp(-99.*t))))
     self.add(kick*expenv(t,.0026,.085),start,.093,-.04,True)
  self.ring(final+.04,note(62),.092,-.32,.38,.033,True)
  self.ring(final+.19,note(69),.040,.24,.30,.044,True)
  self.ring(final+.27,note(74),.038,-.18,.434,.053,True)
 def room(self,source,amount):
  mono=source.mean(1)
  for channel in range(2):
   t=time(.86);h=self.noise(t,280,5800)*expenv(t,.045,.169)
   h/=np.sqrt((h*h).sum())
   h[t<.017]=0.
   for k,level in [(.019,.38),(.037,.26),(.063,.16),(.089,.11)]:
    h[int((k+self.rng.uniform(-.002,.002))*SR)]+=level
   source[:,channel]+=amount*signal.oaconvolve(mono,h.astype('f'))[:self.n]
 def mix(self,dest):
  import subprocess,re
  self.physical()
  self.music_bed()
  assert np.isfinite(self.fx).all()
  self.room(self.fx,.205);self.room(self.music,.235)
  # Broad, gentle compression. Preserve headroom for the impacts.
  master=self.fx+self.music
  t=np.arange(self.n)/SR;rise=fade(t,0.,.028);decay=1.-fade(t,self.duration-.98,self.duration-.025)
  for k in range(2):
   chan=clean(master[:,k],34.,15900.)
   master[:,k]=np.tanh(2.10*chan)*rise*decay
  assert np.isfinite(master).all()and np.max(np.abs(master))>0
  top=np.abs(master).max(1).reshape(len(self.frames),D).max(1)
  path=Path(dest);path.parent.mkdir(parents=True,exist_ok=True)
  wavfile.write(path,SR,(master*.75).astype('f'))
  info=dict(kind=self.kind,seed=self.seed,sample_rate=SR,channels=2,frames=len(self.frames),
      seconds=self.duration,events=self.events,inputs={p:digest(p)for p in sorted(self.loaded)},
      music_rms=rms(self.music),motion_rms=rms(self.fx),peak=float(top.max()),sha256=digest(path))
  path.with_suffix('.json').write_text(json.dumps(info,indent=1)+'\n')
  print(self.kind,len(self.events),'events',round(self.duration,3),'s, peak',round(info['peak'],3),'RMS music/body',round(info['music_rms'],3),round(info['motion_rms'],3))
k0=(.028,.019,.011,.009,.0068)
def audio(plan,path,title,seed=6163):
 q=json.loads(Path(plan).read_text())
 frames=q.get('frames',q.get('shots'));assert int(q['fps'])==30
 Score(frames,title,seed).mix(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('plan');p.add_argument('path');p.add_argument('title')
 p.add_argument('--seed',type=int,default=6163)
 audio(**vars(p.parse_args()))
