"""Compose the measured FlyWire takes and fitted robot. Each frame names
the physical state and neural decision it uses in the exported sheet."""
import json,time,hashlib,sys,argparse
from pathlib import Path
from panel import *
from mux import Encode,ledger,frame
from rollout import footfalls
def read(p):return json.loads(Path(p).read_text())
def sequence(meta):
 out=[]
 for clip in meta['clips']:
  scene=clip['name']
  for j in range(clip['length']):
   idx=clip['start']+j;k=clip['offset']+j
   if scene=='test'and idx==meta['decision']:
    for tick in range(36):
     for r in range(3):
      out.append(dict(shot=k-1,time=j,scene=scene,index=idx-1,decision=idx,tick=tick,source=clip['src'],hold=True))
   out.append(dict(shot=k,time=j,scene=scene,index=idx,decision=idx,tick=None,source=clip['src'],hold=False))
 for j in range(136):out.append(dict(shot=k,time=j,scene='results',index=idx,decision=idx,tick=None,source=clip['src'],hold=True))
 return out
def shadow(im,top=.48,bottom=.67,depth=170):
 y=np.arange(im.height)/depth
 dim=top*np.maximum(0.,1.-y)**1.2+bottom*np.maximum(0.,1.-y[::-1])**1.3
 mask=Image.fromarray((np.minimum(.97,dim)*255.).astype('uint8')[:,None]).resize(im.size)
 return Image.composite(Image.new('RGB',im.size,(5,6,8)),im,mask)
def leader(im,marks,name,label,col,lvl):
 if lvl<=0:return
 w,h=im.size;u,v=marks[name];x=round(w*u);y=round(h*v)
 layer=im.copy();d=ImageDraw.Draw(layer)
 x0=59
 pts=[(x0+86,y-9),(x0+116,y-9),(x0+145,y+1),(x-14,y+1)]
 for off,tone,stroke in ((1,(15,19,23),4),(0,col,2)):
  d.line([(a,b+off)for a,b in pts],fill=tone,width=stroke,joint='curve')
 for rr,cc in [(14,(11,15,18)),(12,col),(10,(15,18,19)),(4,col)]:disc(d,(x,y),rr,cc)
 write(d,(x0-1,y-1),label,22,(9,11,13),570)
 write(d,(x0-1,y-3),label,22,col,570)
 im.paste(blend(im,layer,lvl))
class Project:
 def __init__(self):
  self.meta=m=read('plans/neural.json')
  self.timeline=sequence(m);self.folder=Path('frames/flight')
  self.frames=ledger(self.folder);self.mark=m['decision'];self.hit=m['push']
  self.graph=dict(np.load('fly/circuit.npz'))
  self.maps={};self.events={};self.stats={}
  for name in set(x['src']for x in m['clips']):
   data=dict(np.load('takes/'+name+'.npz'))
   self.maps[name]=Flight(data,self.graph);self.events[name]=[t[0]for t in footfalls(data)[0]]
   self.stats[name]=read('takes/'+name+'.json')['results']
  with np.load('runs/fly01/best.npz')as fw:self.best=int(fw['update'])
  self.numbers=[]
  for k,title in [('fly','Trained on fly wiring'),('muted','Motor output muted'),('rewired','Rewired after training'),('shuffle','Trained on shuffled wiring')]:
   q=read('evaluation/'+k+'/report.json')['tests']['push-00'];self.numbers.append((title,q['success'],q['n']))
  self.prev=None;self.still=None
 def report(self,j):
  im=Image.new('RGB',(1104,1080),INK);d=ImageDraw.Draw(im)
  caps(d,(60,72),'FIRST LIGHT   /   BEL   /   FLYWIRE',18,TEAL,2.)
  write(d,(58,171),'What drove the walk?',58,BONE,575)
  write(d,(61,236),'Walks passed in 96 fresh starts without a push',32,MIST,480)
  for a,(lbl,n,total)in enumerate(self.numbers):
   yy=345+a*132
   write(d,(61,yy),lbl,31,BONE,515)
   write(d,(1038,yy),f'{n} / {total}',27,TEAL if n else GOLD,550,True,'rs')
   d.rounded_rectangle((61,yy+28,1037,yy+42),6,fill=(36,45,54))
   if n:
    d.rounded_rectangle((61,yy+28,61+976*n/total,yy+42),6,fill=TEAL if a==0 else BLUE)
  write(d,(61,887),'The trained controller relied on its connections.',29,BONE,520)
  write(d,(61,935),'Another controller learned with different wiring.',29,MIST)
  write(d,(61,1015),'Data   /   FlyWire Consortium   /   FAFB v783',19,MIST,450,True)
  return im
 def stills(self,j):
  e=self.timeline[j];i=e['index'];k=e['shot'];key=e['source'];scene=e['scene'];local=e['time'];tick=e['tick']
  panel=self.maps[key];r=self.frames[k];m=self.meta['shots'][k]
  assert r['index']==i==m['index'] and r['source']==m['source']=='takes/'+key+'.npz'
  if k!=self.prev:
   self.still=frame(self.folder,k,r);self.prev=k
  im=self.still.copy();assert im.size==(816,1080)
  if scene=='anatomy':
   t=easing(i/71.)
   l=panel.display(i,mode='anatomy',yaw=-21.+21.*t,pitch=7.-2.*t,zoom=1.+.04*t)
   im=shadow(im,.33,.77,226)
   d=ImageDraw.Draw(im)
   caps(d,(50,71),'SIMULATED ACTIVITY',18,BONE,2.)
   write(d,(49,946),'512 cells from the map',44,BONE,560)
   write(d,(50,1000),'Trained to control 21 motor axes',29,BONE,475)
  elif scene=='results':
   l=self.report(local);stats=self.stats[key]
   im=shadow(im,.48,.78,174);d=ImageDraw.Draw(im)
   caps(d,(52,74),'TWELVE-SECOND TEST',18,TEAL,1.7)
   write(d,(49,1012),f"{stats['metres']:.2f} m",46,BONE,520,True)
   write(d,(762,1012),f"{stats['steps']} steps",40,BONE,510,True,'rs')
  else:
   focus={'start':.32,'slide':.65,'early':.86,'test':.72}[scene];M=self.mark
   yaw=4.+16.*np.sin(.0097*j-1.76)
   pitch=6.5+2.7*np.sin(.012*j+.2)
   if scene=='test':
    enter=easing((i-2)/40.)
    focus=.59+.40*enter-.60*easing((i-M-3)/112.)+.27*easing((i-197)/130.)
    yaw=-14.+29.*easing((j-318)/443.)
   elif scene=='start':focus=.08+.32*easing(local/71.)
   l=panel.display(e['decision'],mode=scene,yaw=yaw,pitch=pitch,zoom=1.+1.14*focus,close=min(1.,1.2*focus),detail=tick)
   im=shadow(im,.61,.67,134);d=ImageDraw.Draw(im)
   event=self.events[key];st=sum(t<=i for t in event)
   trace=panel.data;metres=float(trace['state'][0,0,1]-trace['state'][i,0,1])
   err=0.
   if tick is not None:
    caps(d,(48,69),'HOLD   /   ONE DECISION',18,TEAL,1.85)
    write(d,(766,70),'1/30 s',26,BONE,520,True,'rs')
    write(d,(406,1017),'Right leg  /  motor targets',27,BONE,510,False,'ms')
   else:
    update={'start':0,'slide':80,'early':120,'test':self.best}[scene]
    label='UPDATE '+str(update) if scene!='test' else 'WALK TEST   /   UPDATE '+str(update)
    caps(d,(48,69),label,18,TEAL,1.72)
    write(d,(767,70),f'{i/30:.2f} s',25,BONE,500,True,'rs')
    write(d,(48,1017),f'{max(0.,metres):.2f} m',31,BONE,530,True)
    write(d,(767,1017),f'{st} steps' if st!=1 else '1 step',31,BONE,530,True,'rs')
    if scene=='test'and 0<=i-self.hit<38:
     s=i-self.hit;layer=im.copy();g=ImageDraw.Draw(layer)
     x0,y0=round(816*r['marks']['Disc2'][0]),round(1080*r['marks']['Disc2'][1])
     tag=float(np.linalg.norm(trace['impulse'][self.hit]))
     write(g,(50,y0-48),f'{tag:.0f} N·s',33,GOLD,560,True)
     write(g,(50,y0-10),'Torso push',24,BONE)
     g.line([(50,y0+17),(x0-25,y0+17)],GOLD,2)
     disc(g,(x0-25,y0+17),5,GOLD)
     im=blend(im,layer,easing((38-s)/7))
   if scene=='test':
    visible=1. if tick is not None else easing((i-M+16)/12.)*(1.-easing((i-M-22)/18.))
    for name,label,tone in [('HipR','Hip',TEAL),('KneeR','Knee',BONE),('FootR','Ankle',GOLD)]:leader(im,r['marks'],name,label,tone,visible)
  canvas=Image.new('RGB',(1920,1080),INK);canvas.paste(l);canvas.paste(im,(1104,0))
  if j>len(self.timeline)-16:canvas=blend(canvas,Image.new('RGB',canvas.size,(0,0,0)),easing((j-len(self.timeline)+16)/15))
  return canvas
 def render(self,stills=None):
  d=Path('checks/neural-edit');d.mkdir(exist_ok=True,parents=True)
  Path('plans/flight-sheet.json').write_text(json.dumps(dict(fps=30,frames=self.timeline),indent=1)+'\n')
  if stills is not None:
   for j in stills:self.stills(j).save(d/f'frame_{j:05d}.png')
   return
  n=len(self.timeline);enc=Encode('media/work/neural.mp4',n)
  t=time.monotonic()
  for j in range(n):
   page=self.stills(j);enc.write(page)
   if j in (20,99,175,296,417,548,736,852):page.save(d/f'frame_{j:05d}.png')
   if j%75==0:print('FRAME',j,n,round(time.monotonic()-t,2),flush=True)
  enc.finish();print('FINISH neural',n)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stills',nargs='+',type=int)
 Project().render(**vars(p.parse_args()))
