"""Running proof. Read back the exact motion at simulator frequency.
The slow section visits each physics sample once, with no interpolation.
"""
import sys,os,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from lettering import *
from mux import Encode,digest
from training import draw
from replay import repeat
from body import *
from race import ranges
import json
class Meter:
 def __init__(self,path,label='Running trial',seconds=10.,slow=6.,yaw=77.,wide=False):
  self.path=Path(path);self.label=label;self.f=dict(np.load(path));self.z=repeat(self.f,True)
  self.position=com(self.z)
  self.d=self.position[0,1]-self.position[:,1]
  self.speed=np.array([(self.d[j]-self.d[max(0,j-120)])*120./max(1,min(j,120))for j in range(len(self.d))])
  self.touch=self.z[:,[4,9],13]>.5
  self.free=(self.z[:,:,13].max(1)==0)&(self.z[:,[4,9],14:16].min((1,2))>.005)
  self.landings=[(a,b)for a,b in ranges(self.free)if b-a>=6]
  self.paper=np.empty((720,1280,4),'uint8')
  self.angle=yaw;self.wide=wide
  start=int(round(slow*120));end=int(round(min(seconds,(len(self.z)-1)/120.)*120))
  self.schedule=[(t,False)for t in range(0,min(end,start),4)]
  self.schedule+=[(t,True)for t in range(start,min(start+156,end))]
  self.schedule+=[(t,False)for t in range(start+156,end,4)]
  self.start=start;self.end=end
 def frame(self,j):
  t,slow=self.schedule[j];z=self.z[t];d=float(self.d[t]);v=max(0.,self.speed[t])
  # Fixed headroom for high ballistic trajectories.
  scale=3.42 if self.wide else 0.
  yaw=self.angle
  draw(self.paper,self.z[t:t+1],[0],[0],[t],'','',0,0,0,1,t,yaw,True,None,scale)
  img=Image.fromarray(self.paper[:,:,2::-1].copy())
  # Clean split so the actor has its own full-height tracking shot.
  page=Image.new('RGB',(1280,720),(14,18,22));page.paste(img.crop((193,0,1087,720)),(386,0))
  out=ImageDraw.Draw(page)
  def text(x,y,s,size,col=BONE,w=520,mono=False,anchor='ls'):write(out,(x,y),s,size,col,w,mono,anchor)
  line=(49,62,68)
  if not self.wide:
   # Ground marks are projected at the same camera pitch and distance as the grid.
   hip=z[0,:3];w,x,y,h=z[1,3:7]
   head_y=z[1,1]+.477*(2.*(y*h-w*x));cy=hip[1]*.88+head_y*.12
   yy=math.radians(yaw)
   for gate in range(max(0,int(d)-3),int(d)+5):
    y0=float(self.position[0,1])-gate-cy
    ox=833+720*.389*(math.cos(yy)*1.03-math.sin(yy)*y0)
    oy=720*.859+720*.389*math.sin(.116)*(-math.sin(yy)*1.03-math.cos(yy)*y0)+92
    if ox<430 or ox>1246:continue
    out.line((ox,oy-16,ox,oy-4),fill=(151,173,178),width=2)
    text(ox,oy+21,str(gate)+' m',16,(151,173,178),510,True,'ms')
  caps(out,(35,49),'FIRST LIGHT',17,TEAL,2.)
  text(33,95,self.label,36,BONE,615)
  text(35,128,'Original neural controller',20,MIST)
  bar(out,(35,160,316),line)
  caps(out,(36,201),'FORWARD SPEED',15,MIST,1.25)
  text(33,273,f'{v*2.236936:.2f}',63,TEAL,660,True)
  text(345,271,'mph',24,TEAL,520,False,'rs')
  text(35,312,f'{v:.2f} m/s',24,BONE,500,True)
  text(348,312,'1 s avg'if t>=120 else 'from start',18,MIST,450,False,'rs')
  bar(out,(35,344,316),line)
  caps(out,(36,388),'DISTANCE',15,MIST,1.25)
  text(35,438,f'{max(0.,d):.2f} m',36,BONE,550,True)
  bar(out,(35,476,316),line)
  caps(out,(36,522),'BOOT CONTACT',15,MIST,1.25)
  for i,title in enumerate(('L','R')):
   y=566+i*32
   text(35,y,title,18,BONE,600,True)
   out.rectangle((65,y-14,343,y-1),fill=(31,40,47))
   for u,v0 in ranges(self.touch[max(0,t-239):t+1,1-i]):
    sh=239-min(t,239)
    out.rectangle((65+int((sh+u)*1.16),y-14,65+int((sh+v0)*1.16),y-1),fill=TEAL if i==0 else (244,196,146))
  out.line((344,545,344,601),fill=BONE,width=2)
  text(65,626,'2 s history',16,MIST,450)
  text(343,626,'now',16,MIST,450,False,'rs')
  # Show an airborne label only for solver samples with no contact and sole clearance.
  if self.free[t]:label='Both feet clear';clr=TEAL
  elif self.touch[t].all():label='Both feet down';clr=BONE
  elif self.touch[t].any():label='Left support' if self.touch[t,1]else'Right support';clr=BONE
  elif z[:,13].max()>.5:label='Body contact';clr=GOLD
  else:label='Near the ground';clr=MIST
  text(35,676,label,23,clr,565)
  caps(out,(423,50),'PHYSICS REPLAY',15,MIST,1.35)
  text(1242,50,f'{t/120:05.2f} s',21,BONE,530,True,'rs')
  if slow:
   out.rounded_rectangle((747,26,942,64),radius=19,fill=(44,56,58))
   text(844,52,'¼ speed',19,TEAL,590,False,'ms')
  return page
 def render(self,output,stills=False,threads=2):
  d=Path(output);d.mkdir(exist_ok=True,parents=True)
  n=len(self.schedule);k=min(n-1,self.start//4+70)
  for t in self.landings:
   if t[0]>self.start and t[1]<self.start+150:
    k=self.start//4+(t[0]+t[1])//2-self.start;break
  keys={k,min(n-1,48),min(n-1,146),n-1}
  if not stills:enc=Encode(d/'run.mp4',n,1280,720,16,'veryfast',threads)
  for j in range(n):
   if stills and j not in keys:continue
   im=self.frame(j)
   if j==k:im.save(d/'cover.jpg',quality=95)
   if j in keys:im.save(d/f'frame_{j:05d}.png')
   if not stills:enc.write(im)
  if not stills:enc.finish()
  (d/'index.json').write_text(json.dumps(dict(source=str(self.path),sha=digest(self.path),clock_hz=120,video_fps=30,frames=n,
    states=[i for i,s in self.schedule],flight_samples=self.landings),indent=1)+'\n')
  print('FINISH',n,'frames,',len(self.landings),'flight intervals, stills',sorted(keys))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('clip');p.add_argument('output')
 p.add_argument('--title',default='Running trial');p.add_argument('--seconds',type=float,default=10.)
 p.add_argument('--slow',type=float,default=6.);p.add_argument('--yaw',type=float,default=77.)
 p.add_argument('--stills',action='store_true');p.add_argument('--wide',action='store_true')
 p.add_argument('--threads',type=int,default=2);a=p.parse_args()
 Meter(a.clip,a.title,a.seconds,a.slow,a.yaw,a.wide).render(a.output,a.stills,a.threads)
