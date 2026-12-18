"""Synchronized neural network movie, including the very first response to the shove."""
import sys,json,os,time,math,argparse
from pathlib import Path
from excite import *
from mux import ledger,frame,Encode
from rollout import footfalls
from training import draw
def outline(im,xy,s,px,col=BONE,weight=500,mono=False,anchor='ls'):
 d=ImageDraw.Draw(im);write(d,(xy[0],xy[1]+2),s,px,(9,10,13),weight,mono,anchor);write(d,xy,s,px,col,weight,mono,anchor)
def badge(im,point,text,tone):
 x=round(im.width*point[0]);y=round(im.height*point[1])
 d=ImageDraw.Draw(im)
 p=[(157,y-5),(190,y-5),(219,y+4),(x-14,y+4)]
 d.line([(a,b+2)for a,b in p],(12,13,16),4);d.line(p,tone,2)
 for r,c in [(14,(9,10,12)),(12,tone),(10,(9,10,12)),(4,tone)]:disc(d,(x,y+4),r,c)
 outline(im,(51,y+2),text,23,tone,575)
def darken(im):
 rr=np.linspace(0.,1.,im.height)
 a=np.clip(np.abs(rr-.5)*2.-.71,0.,.29)*1.9
 strip=Image.fromarray(np.round(a[:,None]*255.).astype('uint8')).resize(im.size)
 return Image.composite(Image.new('RGB',im.size,(7,8,11)),im,strip)
def steps(plan):
 out=[];explain=plan['decision']
 for j,e in enumerate(plan['shots']):
  idx=e['index']
  if idx==explain:
   for k in range(4):
    for m in range(27):
     out.append(dict(index=idx-1,decision=idx,detail=k,local=m,shot=j-1,hold=True,source=e['source']))
  out.append(dict(index=idx,decision=idx,detail=None,local=0,shot=j,hold=False,source=e['source']))
 return out
class Mind:
 def __init__(self,diagram=False):
  self.plan=json.loads(Path('plans/original.json').read_text())
  self.view=Dense();self.data=self.view.data
  self.words=steps(self.plan);self.motion=[r[0] for r in footfalls(self.data)[0]]
  self.diagram=diagram;self.directory=Path('frames/original');self.rows=ledger(self.directory)
  self.cached=None;self.raw=None;self.lbuf={}
  self.paper=np.empty((1080,1920,4),'uint8')
  assert self.view.src==self.plan['source']
 def right(self,j):
  e=self.words[j];i=e['index'];k=e['shot'];s=e['detail'];f=self.data
  assert self.plan['shots'][k]['index']==i
  if self.cached!=k:
   if self.diagram:
    draw(self.paper,f['state'][i:i+1],[0],[0],[i],'','',0,0,0,1,i,64.-41.*easing(i/210),True)
    self.raw=Image.fromarray(self.paper[:,552:1368,2::-1].copy())
   else:
    r=self.rows[k];assert r['source']==self.plan['source']and r['index']==i
    self.raw=frame(self.directory,k,r)
   self.cached=k
  img=self.raw.copy()if self.diagram else darken(self.raw)
  d=ImageDraw.Draw(img);hit=self.plan['push']
  if s is not None:
   caps(d,(48,64),'FIRST RESPONSE TO THE PUSH',17,TEAL,1.6)
   outline(img,(765,65),'1/30 s',23,BONE,520,True,'rs')
   outline(img,(406,1017),'Paused for one decision',28,BONE,520,False,'ms')
  else:
   caps(d,(48,66),'PHYSICS MODEL' if self.diagram else 'BEL   /   ORIGINAL CONTROLLER',18,TEAL,1.45)
   outline(img,(768,66),f'{i/30:.2f} s',25,BONE,500,True,'rs')
   steps=sum(x<=i for x in self.motion)
   dist=float(f['state'][0,0,1]-f['state'][i,0,1])
   outline(img,(48,1017),f'{max(0.,dist):.2f} m',31,BONE,530,True)
   outline(img,(765,1017),f'{steps} steps'if steps!=1 else'1 step',31,BONE,530,True,'rs')
  if not self.diagram and (s is not None or (hit+1<i<hit+43) or 104<=i<144):
   duration=1. if s is not None else (min(1,(hit+43-i)/9) if i<hit+43 else easing((i-104)/6)*easing((144-i)/6))
   layer=img.copy()
   for name,lbl,tone in [('HipR','Hip',TEAL),('KneeR','Knee',BONE),('FootR','Ankle',GOLD)]:
    if s is None or (s==3 and name=='KneeR'):badge(layer,self.rows[k]['marks'][name],lbl,tone)
   img=blend(img,layer,duration)
  if i==hit or (i<hit and i>=hit-18):
   # Mark the incoming shove, with contact at the end of decision 64.
   if self.diagram:x,y=385,378
   else:x,y=[round(v*w)for v,w in zip(self.rows[k]['marks']['Disc2'],(816,1080))]
   a='18 N·s push' if i==hit else 'Incoming push'
   color=GOLD if i==hit else BONE
   if s!=3:
    outline(img,(51,y-25),a,27,color,620)
    d=ImageDraw.Draw(img);d.line((52,y-4,x-26,y-4),color,2);disc(d,(x-26,y-4),5,color)
  return img
 def compose(self,j):
  e=self.words[j];k=e['decision']-1;s=e['detail']
  if s is not None:
   if s not in self.lbuf:self.lbuf[s]=self.view.display(k,e['index']/78.,detail=s)
   l=self.lbuf[s]
  else:l=self.view.display(k,e['index']/78.)
  r=self.right(j)
  page=Image.new('RGB',(1920,1080),INK);page.paste(l);page.paste(r,(1104,0))
  if self.diagram:return page.resize((1280,720),Image.Resampling.LANCZOS)
  return page
 def render(self,stills=None):
  folder=Path('checks/dense-review' if self.diagram else 'checks/dense-edit')
  folder.mkdir(exist_ok=True,parents=True)
  Path('plans/mind-sheet.json').write_text(json.dumps(dict(fps=30,frames=self.words),indent=1)+'\n')
  if stills is not None:
   for j in stills:self.compose(j).save(folder/f'frame_{j:05d}.png')
   return
  n=len(self.words)
  enc=Encode(folder/'original.mp4',n,1280,720,crf=17,preset='fast',threads=3)if self.diagram else Encode('media/work/original.mp4',n)
  t=time.monotonic()
  for j in range(n):
   image=self.compose(j)
   if j in (20,52,68,102,137,155,179,241,286):image.save(folder/f'frame_{j:05d}.png')
   if j==241:image.save(folder/'cover.jpg',quality=94)
   enc.write(image)
   if j%60==0:print('FRAME',j,n,round(time.monotonic()-t,1))
  enc.finish();print('FINISH',n,'frames')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--diagram',action='store_true');p.add_argument('--stills',nargs='+',type=int)
 a=p.parse_args();Mind(a.diagram).render(a.stills)
