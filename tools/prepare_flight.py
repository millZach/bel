"""Editorial cuts. The solver always owns the pose and global path."""
import numpy as np, json
from pathlib import Path
from choose_view import segment
from rollout import footfalls,metrics
def build(proof=False):
 clips=[];frames=[];markers=[]
 def take(title,src,a,b,**kw):
  rows=segment('takes/'+src+'.npz',a,b,**kw)
  assert len(rows)==b-a
  clips.append(dict(name=title,src=src,start=a,stop=b,offset=len(frames),length=len(rows)))
  frames.extend(rows)
  markers.extend([len(frames)-len(rows),len(frames)-1])
 take('anatomy','fly-start',0,72,kind='face',yaw=34.,end_yaw=2.,height=.735,dist=2.74,elev=3.,offset=.018)
 take('start','fly-start',49,121,yaw=28.,end_yaw=55.,elev=7.,height=2.46,ahead=.043,dist=5.54)
 take('slide','fly-0080',54,141,kind='boots',yaw=72.,end_yaw=57.,elev=6.5,height=1.15,dist=3.94,offset=-.062)
 take('early','fly-0120',87,177,yaw=64.,end_yaw=22.,height=2.43,ahead=.068,elev=4.,dist=5.46)
 path='fly-dev' if proof else 'fly-best'
 f=dict(np.load('takes/'+path+'.npz'))
 total=len(f['state'])-1
 roll=metrics(f);assert roll['success']
 events=footfalls(f)[0]
 # Freeze just before an actual right-leg command during swing.
 cand=[x for x in events if x[1]==0 and x[0]>=45 and x[2]<90]
 assert cand
 a,_,b,_,_=cand[0]
 tick=b+int(np.argmax(f['info'][b:a,10]))
 assert not f['state'][tick-1,4,13]
 p=np.flatnonzero(np.linalg.norm(f['impulse'],axis=1)>0)
 assert len(p)==1
 hit=int(p[0])
 offset=len(frames)
 take('test',path,1,total+1,yaw=66.,end_yaw=26.,elev=5.,height=2.48,ahead=.076,dist=5.93,sigma=9)
 markers.extend([25,94,167,197,224,254,277,offset+tick-2,offset+tick-1,offset+hit-1,offset+hit+12,offset+total//2,offset+total-44])
 meta=dict(clips=clips,shots=frames,fps=30,proof=proof,decision=int(tick),push=hit,pilot=sorted(set(markers)))
 folder=Path('plans');folder.mkdir(exist_ok=True)
 path=folder/('neural-pilot.json' if proof else 'neural.json')
 path.write_text(json.dumps(meta,indent=1)+'\n')
 print('WROTE',path,len(frames),'frames. Decision',tick,'push',hit)
 print('PILOT',' '.join(map(str,meta['pilot'])))
if __name__=='__main__':
 import sys
 build('--proof' in sys.argv)
