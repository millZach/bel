"""Read exact portions of all six training cameras. Retain the entire
selected trial of the featured robot for independent action playback."""
from read_camera import *
from pathlib import Path
import os
sys.path.insert(0,str(root/'tests'))
from camera import verify as replay
from body import HULL
def parse(volume=1):
 lines=[]
 for s in Path(f'plans/volume{volume}.txt').read_text(encoding='utf8').splitlines():
  run,lane,trial,skip,size,title,caption,angle=s.split('|')
  lines.append(dict(run=run,lane=int(lane),trial=int(trial),skip=int(skip),size=int(size),title=title,caption=caption,angle=float(angle)))
 return lines
def fetch(x,series='chronicle'):
 run=x['run'];lane=x['lane'];tr=x['trial']
 directory,info=camera(run);assert HULL==info.get('body','stride')
 checked=json.loads((directory/'checked.json').read_text());assert checked['verified_checksums']
 row=next(a for a in csv.DictReader((root/'checks'/(run+'-attempts.csv')).open())if int(a['camera'])==lane and int(a['trial'])==tr)
 a=int(row['frame']);b=int(row['end']);length=b-a
 assert b-a==int(row['steps']) and length>=x['skip']+x['size']
 pieces=[];camera_files=[]
 for r in csv.DictReader((directory/'index.csv').open()):
  lo=int(r['first']);hi=int(r['last'])+1
  if hi<=a or lo>=b:continue
  src=directory/r['file']
  assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256']
  camera_files.append(dict(name=src.relative_to(root).as_posix(),sha256=r['sha256']))
  idx=slice(max(a,lo)-lo,min(b,hi)-lo)
  with np.load(src)as f:
   keys='state desired trial start frame config initial impulse'.split()
   for key in ('floor_friction','terrain'):
    if key in f:keys.append(key)
   pieces.append({k:f[k][idx] for k in keys})
 req={k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}
 assert len(req['state'])==length and np.all(req['trial'][:,lane]==tr)
 featured=dict((k,v[:,lane])for k,v in req.items())
 featured.update(source=run,lane=info['lanes'][lane],at=np.arange(a,b),geometry=HULL,settings=np.array(info.get('settings',[30,120,16,5]),int))
 replay(featured)
 source=Path('takes')/series/f'{run}-{lane}-{tr}.npz'
 source.parent.mkdir(exist_ok=True,parents=True)
 np.savez_compressed(source,**featured)
 board=source.with_suffix('.views.npz')
 views={k:req[k]for k in ('state','trial','frame','start','terrain') if k in req}
 if 'floor_friction' in req:
  views['grip']=np.sqrt(req['config'][:,:,0]*req['floor_friction'])
  views['slippery']=req['floor_friction'] < req['config'][:,:,0]-.0001
 np.savez_compressed(board,**views)
 meta=dict(x,source=source.as_posix(),views=board.as_posix(),cameras=camera_files,lanes=info['lanes'],worlds=info['worlds'],
    frame=a,stop=b,step=info['update_steps'],identical=True,
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),viewsha=hashlib.sha256(board.read_bytes()).hexdigest())
 source.with_suffix('.json').write_text(json.dumps(meta,indent=1)+'\n')
def collect(volume=1,series='chronicle'):
 scenes=[];frames=[];sections=[r.split('|')[1]for r in Path('plans/training.txt').read_text().splitlines()if r]
 for row in parse(volume):
  run=row['run'];f=Path('takes')/series/(run+'-'+str(row['lane'])+'-'+str(row['trial'])+'.json')
  meta=json.loads(f.read_text())
  assert all(row[k]==meta[k]for k in row)
  for key,hash_key in (('source','sha256'),('views','viewsha')):
   assert hashlib.sha256(Path(meta[key]).read_bytes()).hexdigest()==meta[hash_key]
  meta['chapter']=sections.index(run)+1
  meta['at']=len(frames)
  scenes.append(meta)
  for j in range(row['size']):
   k=j+row['skip']
   frames.append(dict(source=meta['source'],index=k,tag=run,segment=len(scenes)-1,step=meta['frame']+k,pan=-.12))
 if volume==2:
  assert sorted({x['chapter']for x in scenes})==list(range(18,len(sections)+1))
  result=dict(fps=30,title='Bel   /   Beyond the first steps',frames=frames,scenes=scenes,
   first_chapter=18,last_chapter=len(sections))
  Path('plans/'+series+'.json').write_text(json.dumps(result,indent=1)+'\n')
  print('Total',len(frames),len(frames)/30.,'seconds',len(scenes),'clips')
  return
 assert sorted({x['chapter']for x in scenes})==list(range(1,18))
 test=Path('takes/even-120.npz')
 with np.load(test)as f:
  assert int(f['hz'])==120 and len(f['state'])>1219
  assert str(f['source'])=='evaluation/relay-precision/pace-518-first.npz'
 for j in range(150):
  frames.append(dict(source=test.as_posix(),index=620+4*j,tag='retest',segment=-1,step=620+4*j,physical_hz=120,rate=4,pan=-.07))
 result=dict(fps=30,title='Bel   /   The first million attempts',frames=frames,scenes=scenes,retest_sha=hashlib.sha256(test.read_bytes()).hexdigest())
 Path('plans/chronicle.json').write_text(json.dumps(result,indent=1)+'\n')
 print('Total',len(frames),len(frames)/30.,'seconds',len(scenes),'clips')
if __name__=='__main__':
 volume=2 if '--second' in sys.argv else 1
 series='chronicle2' if volume==2 else 'chronicle'
 if '--join'in sys.argv:collect(volume,series)
 else:
  for x in parse(volume):
   d,info=camera(x['run'])
   if info.get('body','stride')==HULL:fetch(x,series)
