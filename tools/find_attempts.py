"""Inventory the actual six camera streams. Find falls and unbroken recovery attempts."""
from read_camera import *
from body import up
import collections
def catalogue(run,out):
 d,meta=camera(run);lanes=meta['lanes'];H=meta['update_steps']
 storage=[{} for _ in lanes];rows=[]
 def save(j):
  if not storage[j]:return
  seq=storage[j];s=np.concatenate(seq['z']);a=seq['first'];b=a+len(s)
  hip=s[:,0,2];support=s[:,[4,9],13].sum(1)
  floor=s[:,[0,1],13].max(1)>.5
  other=s[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
  upright=(hip>.87)&(up(s[:,0])>.69)&(up(s[:,1])>.70)&(support>=1)&(~other)
  down=np.nonzero(floor)[0]
  t=-1 if len(down)==0 else int(down[0])
  src=upright[t+1:] if t>=0 else []
  outcome=np.nonzero(np.convolve(np.asarray(src,int),np.ones(12),'valid')==12)[0]if len(src)>=12 else []
  takeup=t+1+int(outcome[0])if len(outcome)else -1
  rows.append(dict(camera=j,world=lanes[j]+1,trial=seq['id'],frame=a,end=b,update=1+a//H,last_update=1+(b-1)//H,steps=len(s),
   hit=t,down_frames=int(floor.sum()),regained=takeup,finish=int(upright[-12:].all()),final_hip=round(float(hip[-1]),4),
   minimum=float(np.round(hip.min(),4)),peak_gap_mm=round(float(s[:,:,22].max()*1000),3),
   forward=round(float(s[0,0,1]-s[-1,0,1]),3),inverted=int(up(s[:,1]).min()<-.62)))
  storage[j]={}
 for a,b,f in stream(run):
  z=f['state'];cuts=f['start'];tr=f['trial']
  for j in range(len(lanes)):
   ids=np.unique(np.r_[0,np.nonzero(cuts[:,j])[0],len(z)])
   for l,r in zip(ids,ids[1:]):
    if cuts[l,j]:
     save(j);storage[j]=dict(z=[],id=int(tr[l,j]),first=a+l)
    storage[j]['z'].append(z[l:r,j].copy())
 for j in range(len(lanes)):save(j)
 rows.sort(key=lambda r:r['frame'])
 with Path(out).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 took=[r for r in rows if r['regained']>r['hit']>=0 and r['down_frames']>=3]
 print(run,len(rows),'trials',sum(r['hit']>=0 for r in rows),'body hits',len(took),'rose',sum(r['finish'] for r in took),'finished upright')
 if took:print('First',took[0]);print('Last',took[-1])
if __name__=='__main__':
 for run in sys.argv[1:]:catalogue(run,root/'checks'/(run+'-attempts.csv'))
