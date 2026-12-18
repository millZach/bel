"""Read the six selected training worlds. A take cannot cross an episode boundary."""
from pathlib import Path
import numpy as np,hashlib,csv,json,sys,argparse
root=Path(__file__).resolve().parents[1]
def camera(run):
 d=root/'runs'/run/'camera'
 return d,json.loads((d/'slate.json').read_text())
def stream(run,verify=False):
 d,info=camera(run);next_index=0
 for row in csv.DictReader((d/'index.csv').open()):
  path=d/row['file'];a=int(row['first']);b=int(row['last'])+1
  assert a==next_index and b-a==int(row['frames'])
  if verify:assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],path
  with np.load(path)as rec:
   assert rec['start'].shape==(b-a,len(info['lanes']))
   yield a,b,rec
  next_index=b
def check(run):
 d,info=camera(run)
 expected=json.loads((d.parent/'config.json').read_text())['updates']*info['update_steps']
 n=len(info['lanes']);trial=np.zeros(n,int);local=np.zeros(n,int);last=0
 for a,b,f in stream(run,True):
  tr=f['trial'];cut=f['start'];frame=f['frame']
  assert np.array_equal(trial+np.cumsum(cut,0),tr)
  assert np.array_equal(frame,np.where(cut,1,np.vstack((local,frame[:-1]))+1))
  assert np.isfinite(f['state']).all() and np.isfinite(f['desired']).all()
  if info.get('body')=='grip':
   mu=f['floor_friction']
   assert mu.shape==(b-a,n) and np.isfinite(mu).all() and (mu>=0.).all()
  trial=tr[-1];local=frame[-1];last=b
 assert expected==last,(expected,last)
 note=dict(cameras=n,per_camera=last,fps=info['fps'],sampled_trials=trial.tolist(),verified_checksums=True,
           start_markers='All episode changes account for exactly one reset, no missing or repeated decision frames.')
 (d/'checked.json').write_text(json.dumps(note,indent=2)+'\n')
 print('VERIFIED',run,n,'lanes',last,'steps each',trial,'trials',sum(trial))
def take(run,lane,tr,path):
 d,info=camera(run);assert 0<=lane<len(info['lanes'])
 chunks=[];seen=False
 for a,b,f in stream(run):
  ids=f['trial'][:,lane]
  if ids[0]>tr:break
  if ids[-1]<tr:continue
  mask=np.nonzero(ids==tr)[0]
  sub={k:f[k][mask,lane] for k in f.files if k!='ticks'}
  sub['at']=a+mask
  chunks.append(sub)
 assert len(chunks)
 clip={k:np.concatenate([x[k]for x in chunks])for k in chunks[0]}
 assert clip['start'][0] and clip['start'].sum()==1
 clip['source']=run;clip['lane']=info['lanes'][lane]
 clip['settings']=np.array(info.get('settings',[30,120,16,5]),int)
 clip['geometry']=info.get('body','stride')
 clip['update']=clip['at']//info['update_steps']+1
 from env import sense
 clip['info']=sense(clip['state'],clip['desired'],0.,0.)[1]
 dest=Path(path);dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**clip)
 print('TAKE',path,'frames',len(clip['state']),'updates',clip['update'][[0,-1]])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run',nargs='+');p.add_argument('--take',nargs=3)
 a=p.parse_args()
 for run in a.run:
  if a.take:take(run,int(a.take[0]),int(a.take[1]),a.take[2])
  else:check(run)
