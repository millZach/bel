"""Bel's recorded training reels. Raw six-world windows, one larger camera.
Quarter-second markers and world identifiers are driven by the recordings."""
from pathlib import Path
import sys,argparse,json,time,numpy as np
from functools import lru_cache
from lettering import *
from mux import Encode,digest
from training import draw
BG=(14,18,22);FAINT=(104,124,131);RAIL=(47,61,68);PALE=(201,214,213)
@lru_cache(maxsize=3)
def footage(path,expected):
 assert digest(path)==expected
 with np.load(path)as f:return dict(f)
def fill(state,lane,tr,step,frame,angle,buf,high,terrain=None):
 draw(buf,state[None],[lane],[tr],[step],'','',0,0,0,1,frame,angle,True,terrain,high)
 return Image.fromarray(buf[:,:,2::-1].copy())
def stamp(n):return f'{n//108000:02d}:{n//1800%60:02d}:{n//30%60:02d}.{n%30:02d}'
class Edit:
 def __init__(self,series='chronicle'):
  self.plan=json.loads(Path('plans/'+series+'.json').read_text())
  self.first=self.plan.get('first_chapter',1);self.last=self.plan.get('last_chapter',17)
  self.title=self.plan['title'].split('/')[-1].strip()
  self.edits=self.plan['frames'];self.cuts=self.plan['scenes']
  self.n=len(self.edits)
  self.large=np.empty((600,1066,4),'uint8');self.small=np.empty((116,206,4),'uint8')
 def proof(self,i,event):
  z=footage(event['source'],self.plan['retest_sha'])['state'];tick=event['index']
  page=Image.new('RGB',(1280,720),BG);d=ImageDraw.Draw(page)
  a=74.-33.*easing((tick-700)/485.)
  im=fill(z[tick],0,0,tick,tick,a,self.large,0.)
  page.paste(im.crop((57,0,1009,600)),(0,64))
  caps(d,(24,40),'FIRST LIGHT',15,TEAL,1.32)
  d.line((185,16,185,48),RAIL,1)
  write(d,(208,41),'Bel',28,BONE,645)
  write(d,(275,39),self.title,19,PALE,460)
  write(d,(925,39),'RETEST',17,TEAL,600,True,'rs')
  write(d,(24,104),'FROZEN CONTROLLER',16,TEAL,565,True)
  write(d,(22,162),'Even stride',40,BONE,600)
  write(d,(24,196),'Revised contact solve',19,PALE,460)
  cap=json.loads(Path('evaluation/rhythm/relay-precision-pace-518-first.json').read_text())
  stats=cap['metrics']
  caps(d,(986,116),'STEP TIMING',15,TEAL,1.38)
  write(d,(985,159),'Trial average',25,BONE,545)
  for l,(name,label,joint)in enumerate((('R','Right',4),('L','Left',9))):
   y=232+l*130
   disc(d,(995,y-6),7,TEAL if z[tick,joint,13]>.5 else(54,71,74))
   write(d,(1017,y),label,20,PALE,550)
   write(d,(984,y+61),f'{stats[name+"_step_ms"]:.0f} ms',43,BONE,580,True)
   for k in range(240):
    d.line((986+k,y+84,986+k,y+94),TEAL if z[tick-239+k,joint,13]>.5 else RAIL)
  write(d,(986,506),'Foot contact   /   2 s',17,MIST,480)
  bar(d,(986,547,240),RAIL)
  write(d,(986,595),'Motor commands',19,PALE,520)
  write(d,(986,637),'30 per second',24,TEAL,535)
  write(d,(24,700),'Test footage   /   Real time',17,PALE,510)
  write(d,(1258,700),'Solver time  '+f'{tick/120:.2f} s',17,PALE,500,True,'rs')
  if i>=self.n-18:page=blend(page,Image.new('RGB',page.size,BG),easing((i-self.n+18)/17.))
  return page
 def paint(self,i):
  if self.edits[i]['segment']==-1:return self.proof(i,self.edits[i])
  event=self.edits[i];c=self.cuts[event['segment']];j=event['index'];within=j-c['skip']
  q=footage(c['views'],c['viewsha']);l=c['lane'];lanes=c['lanes']
  states=q['state'][j];tr=q['trial'][j];k=q['frame'][j];total=event['step']
  num=c['chapter'];run=c['run'];roll=run in('walkfilm','risefilm')
  assert tr[l]==c['trial'] and total==c['frame']+j
  page=Image.new('RGB',(1280,720),BG);d=ImageDraw.Draw(page)
  high=3.48 if run=='leap01'else 2.92 if run=='flip01'else 0.
  if self.first>1 and run.startswith(('flip','leap')):high=3.65 if run=='flip02' else 3.06
  def ground(u):
   return q['terrain'][j,u:u+1] if 'terrain' in q else None
  angle=c['angle'];main=fill(states[l],lanes[l],tr[l],k[l],total,angle,self.large,high,ground(l))
  page.paste(main.crop((57,0,1009,600)),(0,64))
  # The featured world has its own slate. The other five remain synchronized.
  caps(d,(24,40),'FIRST LIGHT',15,TEAL,1.32)
  d.line((185,16,185,48),RAIL,1)
  write(d,(208,41),'Bel',28,BONE,645)
  write(d,(275,39),self.title,19,PALE,460)
  write(d,(925,39),f'RUN   {num:02d} / {self.last:02d}',17,TEAL,600,True,'rs')
  write(d,(974,39),'OTHER WORLDS',15,MIST,525,True)
  write(d,(1257,39),f'6 / {c["worlds"]}',15,PALE,525,True,'rs')
  margin=24
  stamp1=f'WORLD  {lanes[l]+1:03d}'
  write(d,(margin,99),stamp1,16,TEAL,550,True)
  write(d,(926,99),f'TRY  {tr[l]:04d}',17,MIST,540,True,'rs')
  title=c['title']
  size=min(40,int(302/max(.1,font(40,597).getlength(title))*40))
  write(d,(margin-2,157),title,size,BONE,597)
  write(d,(margin,192),c['caption'],18,PALE,458)
  if roll:write(d,(margin,222),'Exact seed replay',16,MIST,520,True)
  for y,side,b in [(555,'L',9),(593,'R',4)]:
   on=states[l,b,13]>.5
   disc(d,(margin+6,y),6,TEAL if on else (65,80,86))
   write(d,(margin+25,y+6),side,17,TEAL if on else MIST,570,True)
  write(d,(margin,634),'Boot contact',15,MIST,515)
  if 'grip' in q:
   tone=GOLD if q['slippery'][j,l] else MIST
   write(d,(926,632),f"Friction  {q['grip'][j,l]:.3f}",18,tone,565,True,'rs')
  elif run.startswith(('flip','rise')) and states[l,[0,1],13].max()>.5 and (self.first>1 or run=='flip01'):
   write(d,(926,632),'Body contact',17,GOLD,575,True,'rs')
  elif (run in ('sprint01','power01','relay01','stride01','tempo01','dash01','leap01') or (self.first>1 and run.startswith(('flip','leap','start','velocity','speed','brake')))) and states[l,:,13].max()==0 and states[l,[4,9],14:16].min()>.005:
   write(d,(926,632),'Airborne',17,TEAL,575,True,'rs')
  d.line((952,63,952,664),RAIL,2)
  for r,u in enumerate(t for t in range(6)if t!=l):
   top=66+120*r
   mini=fill(states[u],lanes[u],tr[u],k[u],total,angle,self.small,high,ground(u))
   page.paste(mini,(957,top))
   color=TEAL if k[u]<6 else MIST
   write(d,(1179,top+38),f'W {lanes[u]+1:03d}',16,PALE,550,True)
   write(d,(1179,top+65),f'#{tr[u]:04d}',15,color,530,True)
   if k[u]<=4:write(d,(1179,top+92),'RESET',14,TEAL,570,True)
   if states[u,[0,1],13].max()>.5:disc(d,(1252,top+33),4,GOLD)
   if r<4:bar(d,(956,top+117,324),RAIL)
  write(d,(24,700),f'Update {total//c["step"]+1:,}',18,BONE,520,True)
  write(d,(236,700),'Training footage   /   Real time',17,MIST,475)
  write(d,(1258,700),f'Run time  {stamp(total)}',17,PALE,500,True,'rs')
  count=self.last-self.first+1
  spacing=min(21,357//count)
  for pos in range(count):
   a=595+spacing*pos
   chapter=self.first+pos
   d.rectangle((a,690,a+spacing-6,694),TEAL if chapter==num else FAINT if chapter<num else RAIL)
  if i>=self.n-18:page=blend(page,Image.new('RGB',page.size,BG),easing((i-self.n+18)/17.))
  return page
def run(stills=False,series='chronicle'):
 edit=Edit(series)
 out=Path('checks')/series;out.mkdir(exist_ok=True,parents=True)
 # Include the critical take-off, inversion and landing in the proof.
 selected=[edit.n-112,edit.n-35]
 for c in edit.cuts:
  selected.append(c['at']+min(c['size']//2,44))
  if c['run'].startswith(('leap','flip','rise03')):selected.extend(c['at']+k for k in (8,18,27,59) if k<c['size'])
  if c['run']=='start01':selected.extend(c['at']+k for k in (0,6,16))
 if not stills:enc=Encode('media/work/'+series+'.mp4',edit.n,1280,720,16,'veryfast',1)
 for i in range(edit.n):
  if stills and i not in selected:continue
  page=edit.paint(i)
  if i in selected:page.save(out/f'frame_{i:05d}.png')
  if not stills:enc.write(page)
  if i%120==0:print('EDIT',i,flush=True)
 if not stills:enc.finish()
 print('STILLS',sorted(selected));print('COMPLETE',edit.n,'frames')
if __name__=='__main__':run('--stills'in sys.argv,'chronicle2' if '--second' in sys.argv else 'chronicle')
