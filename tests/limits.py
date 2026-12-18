"""Frozen-controller stress tests in the original 600 m square arena.
New seeds, no extra optimization, no recovery calls, no state changes after spawn.
"""
from pathlib import Path
import csv,json,sys,hashlib,argparse
import numpy as np
from rollout import *
DIRECTIONS=['Forward','Forward right','Right','Back right','Back','Back left','Left','Forward left']
# In robot coordinates right is -X, forward is -Y. Positive angle to its right.
def push_trials(n,seed):
 c,s,p=conditions(n,seed,low=.54,high=.72)
 d=np.arange(n)%8
 a=np.deg2rad(45.*d)
 vectors=np.stack((-np.sin(a),-np.cos(a),np.zeros(n)),axis=1).astype('f')
 return c,s,p,vectors
def single(row,index):
 v=metrics(row);z=row['state'];T=(len(z)-1)/30.
 f=footfalls(row)[0];contacts=z[:,[4,9],13].sum(1)
 box=z[:,0,:3];far=np.max(np.abs(box[:,:2]))
 a=np.arange(0,len(box),30)
 # A smooth measure of horizontal travel that ignores small within-step bobs.
 progress=float(np.linalg.norm(np.diff(box[a,:2],axis=0),axis=1).sum())
 w,x,y,u=z[-1,0,3:7]
 yaw=float(np.rad2deg(np.arctan2(2.*(w*u+x*y),1.-2.*(y*y+u*u))))
 flat=int(not v['other'] and v['finish'] and v['metres']>.62*T*row['speed'] and len(f)>=int(1.22*T))
 last=np.array([x[0]for x in f]);advanced=int((last>len(box)-61).sum())
 v.update(id=index,command=float(row['speed']),yaw_deg=yaw,uninterrupted=flat,walked_to_end=int(flat and advanced>=2),
    last_2s_steps=advanced,max_lateral=float(np.abs(box[:,0]).max()),progress=progress,within_floor=int(far<290.),
    last_second_forward=float(box[-31,1]-box[-1,1]),both_off=int((contacts==0).sum()),
    max_torque=float(np.max(np.abs(z[:,:,16:19]))))
 assert v['within_floor'] and v['resets']==0 and row['mode'].max()==0
 return v
def summary(rows):
 q={'n':len(rows)}
 for k in ('success','finish','hit','other','walked_to_end','uninterrupted'):
  q[k]=int(sum(x[k] for x in rows))
 for k in ['steps','metres','lateral','velocity','max_lateral','progress','yaw_deg','last_second_forward','max_torque','max_pivot_gap']:
  v=np.array([r[k]for r in rows])
  q[k]={'avg':float(v.mean()),'min':float(v.min()),'max':float(v.max()),'median':float(np.median(v))}
 return q
def run(name,path,short=False,threads=5):
 d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
 actor=load(path);push={};endurance={};speed={}
 def measure(label,c,s,p,sec,force=None,save=False):
  b=simulate(actor,c,s,p,seconds=sec,threads=threads,push=force)
  rows=[single(episode(b,i),i)for i in range(len(c))]
  if label.startswith('impulse'):
   for i,v in enumerate(rows):v.update(direction=DIRECTIONS[i%8],impulse=float(label[-3:]))
  with (d/(label+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  if save:
   write(d/(label+'-first.npz'),b,0,model=path,slot=0)
   k=int(np.argmin([r['metres']for r in rows]))
   if k:write(d/(label+'-shortest.npz'),b,k,model=path,slot=k)
  m=summary(rows)
  print(label,len(rows),'trials',m['success'],'strict',m['walked_to_end'],'continuous',m['hit'],'down',round(m['metres']['avg'],2),'m',round(m['velocity']['avg'],3),'m/s',flush=True)
  if label.startswith('impulse'):
   m['headings']={h:{k:sum(int(q[k])for q in rows[i::8])for k in ['success','finish','other','hit']}for i,h in enumerate(DIRECTIONS)}
  return m
 n=8 if short else 192
 for count in ([0,45]if short else (0,10,18,25,32,40,50,55,60,65,70,80,90,100)):
  c,s,p,vectors=push_trials(n,257339)
  push[str(count)]=measure(f'impulse-{count:03d}',c,s,p,7,{60:vectors*count},save=(count in (25,40,65)))
 for v in ([.65]if short else (.25,.35,.45,.55,.65,.75,.85,.95,1.05,1.2)):
  c,s,p=conditions(4 if short else 48,438613,v)
  speed[str(v)]=measure('speed-%03d'%round(100*v),c,s,p,12)
 duration=7 if short else 300
 c,s,p=conditions(4 if short else 48,972217,.64)
 endurance=measure('distance',c,s,p,duration,save=True)
 result=dict(controller=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),short=short,
             directions=DIRECTIONS,push=push,speed=speed,endurance=endurance,seconds=duration)
 (d/'report.json').write_text(json.dumps(result,indent=2,default=float)+'\n')
 print('FINISH',name)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('path');p.add_argument('--short',action='store_true')
 p.add_argument('--threads',type=int,default=5)
 run(**vars(p.parse_args()))
