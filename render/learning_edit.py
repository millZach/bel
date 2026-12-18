"""Document the first walk and recovery with continuous physical shots and
two synchronized inserts from the six-world training log. Every source index,
including trial boundaries, is available in the edit decision list."""
import sys,numpy as np,csv,json,argparse
from functools import lru_cache
from pathlib import Path
from lettering import *
from mux import frame,ledger,Encode,digest
from training import draw,camera
ROOT=Path(__file__).resolve().parents[1]
W,H=1920,1080
@lru_cache(maxsize=18)
def data(src):
 with np.load(src)as f:return dict(f)
@lru_cache(maxsize=4)
def recording(run):
 d,info=camera(run)
 entries=list(csv.DictReader((d/'index.csv').open()))
 hist=[0]+[int(x['episodes'])for x in csv.DictReader((d.parent/'history.csv').open())]
 check=json.loads((d/'checked.json').read_text());assert check['verified_checksums'] and int(entries[-1]['last'])==check['per_camera']-1
 return d,info,entries,hist
def build(path='plans/learning.json'):
 raw=json.loads(Path(path).read_text())
 sequence=[];cuts=[]
 def insert(run,first,stop,tag,title,label):
  d,info,entries,hist=recording(run)
  assert 0<=first<stop<=int(entries[-1]['last'])+1
  cuts.append(dict(tag=tag,start=len(sequence),length=stop-first,run=run,index=first))
  cache={}
  for j in range(first,stop):
   row=next(e for e in entries if int(e['first'])<=j<=int(e['last']))
   src=(d/row['file']).relative_to(ROOT).as_posix()
   k=j-int(row['first'])
   if src not in cache:
    assert digest(src)==row['sha256'];cache[src]=data(src)
   q=cache[src]
   sequence.append(dict(training_grid=True,source=src,index=k,run=run,global_step=j,tag=tag,
         title=title,label=label,trial=q['trial'][k].tolist(),new_attempt=q['start'][k].tolist()))
 for cut in raw['cuts']:
  tag=cut['tag']
  if tag=='slide':
   insert('walkfilm',40,139,'school','The first attempts','Learning to balance   /   Seed replay')
  if tag=='training-rise':
   r=data(cut['source']);first=int(r['at'][0])
   insert('rise03',first-109,first,'recovery-school','Learning to get up','Watch world 001   /   Upper left')
  assert cut['sha256']==digest(cut['source'])
  cuts.append(dict(cut,shot=cut['start'],start=len(sequence)))
  for j in range(cut['length']):
   k=cut['start']+j;s=raw['shots'][k]
   assert s['source']==cut['source'] and s['index']==cut['index']+j and s['tag']==tag
   sequence.append(dict(tag=tag,shot=k,source=s['source'],index=s['index'],local=j,length=cut['length'],pan=.16))
 # Prove sequence continuity on either side of the training-floor inserts.
 for i,x in enumerate(sequence):
  if i==0:continue
  y=sequence[i-1]
  if x['tag']=='school' and y['tag']=='try':
   assert x['global_step']==int(data(y['source'])['at'][y['index']])+1
  if x['tag']=='training-rise' and y['tag']=='recovery-school':
   assert int(data(x['source'])['at'][x['index']])==y['global_step']+1
  if x['tag']=='return' and y['tag']=='return':assert x['index']==y['index']+1
 p=dict(title=raw['title'],fps=30,cuts=cuts,frames=sequence,plan_sha256=digest(path))
 Path('plans/learning-sheet.json').write_text(json.dumps(p,indent=1)+'\n')
 print('EDIT',len(sequence),'frames',[(r['tag'],r['start'])for r in cuts])
 return p
def grid(x,buffer):
 d,info,entries,hist=recording(x['run']);i=x['index'];index=x['global_step']
 q=data(x['source']);u=index//info['update_steps']
 draw(buffer,q['state'][i],info['lanes'],q['trial'][i],q['frame'][i],x['title'],x['label'],u+1,len(hist)-1,hist[u],info['worlds'],index,62.)
 return Image.fromarray(buffer[:,:,2::-1].copy())
@lru_cache(maxsize=1)
def vignette():
 x=np.linspace(0.,1.,W)[None,:];y=np.linspace(0.,1.,H)[:,None]
 fog=.49*np.maximum(0.,1.-x/.415)**1.72+.28*np.maximum(0.,1.-y/.28)**2+.56*np.maximum(0.,(y-.72)/.28)**2
 return Image.fromarray((255.*np.clip(fog,0.,.79)).astype('uint8'))
def labels(item):
 name=item['tag'];q=data(item['source']);idx=item['index'];z=q['state']
 if name=='return':
  impact=int(np.nonzero(np.linalg.norm(q['impulse'],axis=1)>.5)[0][0])
  momentum=np.linalg.norm(q['impulse'][impact])
  if idx<impact:return 'One continuous test','Walking controller',''
  if idx<94:return f'{momentum:.1f} N·s','Forward shove',''
  if idx<109:return 'Floor contact','Waiting for impact to settle',''
  if idx<167:return 'Getting up','Recovery controller',''
  distance=float(z[167,0,1]-z[idx,0,1]);return 'Walking again','Walking controller',f'{max(0.,distance):.2f} m after recovery'
 if name=='push' and idx>=64:return '18 N·s shove','No fall or reset',''
 if name=='walk':
  d=float(z[8,0,1]-z[idx,0,1])
  return 'Walking freely','33,984 training episodes',f'{max(0.,d):.2f} m'
 stats={
  'passive':('Bel learns to walk','Motors off',''),
  'explore':('Before training','Exploring the controls',''),
  'try':('Attempt 1','World 001   /   Seed replay',''),
  'slide':('Sliding','Update 80   /   Test',''),
  'steps':('First strides','Update 120   /   Test',''),
  'close':('21 motor axes','Update 600   /   Test',''),
  'boots':('Foot contact','30 decisions per second',''),
  'push':('Balance test','Walking controller',''),
  'training-rise':('Back on his feet','World 001   /   Attempt 95','')}
 return stats[name]
def compose(im,x,num,total):
 tag=x['tag'];j=x['local'];n=x['length']
 title,sub,value=labels(x)
 base=Image.composite(Image.new('RGB',im.size,(6,9,12)),im,vignette())
 d=ImageDraw.Draw(base)
 caps(d,(74,86),'FIRST LIGHT    /    BEL',20,TEAL,1.44)
 body=base.copy();p=ImageDraw.Draw(body)
 size=64 if len(title)<17 else 56
 write(p,(70,177),title,size,BONE,585)
 write(p,(74,228),sub,31,BONE,460)
 if value:write(p,(74,992),value,30,BONE,525,True)
 if tag=='return':
  write(p,(1845,990),f'{j/30:05.2f} s',34,BONE,560,True,'rs')
  caps(p,(74,944),'UNBROKEN TAKE',19,TEAL,1.6)
  q=data(x['source']);at=x['index']
  assert int(q['mode'][at])==(0 if at<94 or at>=167 else 1 if at<109 else 2)
 elif tag=='training-rise':
  write(p,(75,988),'Training footage',28,TEAL,545)
 elif tag in ('walk','close','boots'):
  z=data(x['source'])['state'][x['index']]
  for k,(side,name) in enumerate(((4,'R'),(9,'L'))):
   pos=1692+k*108
   disc(p,(pos,982),9,TEAL if z[side,13]>.5 else (66,75,80))
   write(p,(pos+23,991),name,27,BONE,560,True)
 t=min(1.,(j+2)/9.,(n-j+1)/7.)
 res=blend(base,body,easing(t))
 if num<11:res=blend(Image.new('RGB',im.size,(5,7,11)),res,easing((num+1)/11.))
 if num>=total-22:res=blend(res,Image.new('RGB',im.size,(5,7,11)),easing((num-total+22)/21.))
 return res
def edit(stills=None,map_only=False):
 plan=build();seq=plan['frames'];n=len(seq)
 if map_only:return
 directory=Path('frames/learning');rows=ledger(directory)
 out=Path('checks/learning-edit');out.mkdir(exist_ok=True,parents=True)
 screen=np.empty((H,W,4),'uint8')
 if stills is None:
  assert set(rows)==set(r['shot']for r in seq if 'shot'in r)
  enc=Encode(Path('media/work/learning.mp4'),n)
 for num,r in enumerate(seq):
  if stills is not None and num not in stills:continue
  if r.get('training_grid'):img=grid(r,screen)
  else:
   i=r['shot'];record=rows[i]
   assert r['source']==record['source']and r['index']==record['index']
   img=compose(frame(directory,i,record),r,num,n)
  if stills is not None or num%90==32:img.save(out/f'frame_{num:05d}.png')
  if stills is None:enc.write(img)
  if num%60==0:print('FRAME',num,flush=True)
 if stills is None:enc.finish()
 print('FINISH',len(stills)if stills else n)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stills',nargs='+',type=int);p.add_argument('--map-only',action='store_true')
 edit(**vars(p.parse_args()))
