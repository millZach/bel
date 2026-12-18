"""End-to-end check of the filmed sprint. Re-solve every physics step
from the motor commands. Validate edit timing and contact sound against
that independent result, and inspect every presented suit pose."""
from replay import repeat
from body import *
import sys,json,argparse
sys.path.insert(0,str(Path('render').resolve()))
from mux import digest,verify
from posture import motion
def check(folder,final=False,plan_file='plans/sprint.json',name='sprint'):
 root=Path(folder)
 plan=json.loads(Path(plan_file).read_text())
 source=plan['source'];take=plan['recording']
 assert digest(source)==plan['source_sha256'] and digest(take)==plan['replay_sha256']
 blocks='hand_fit' in plan
 if not blocks:motion(source,12)
 z=repeat(dict(np.load(source)),True)
 with np.load(take)as f:assert int(f['hz'])==120 and np.array_equal(z,f['state'])
 ledger={}
 for f in sorted(root.glob(('render'if final else'validation')+'-*.jsonl')):
  for line in f.read_text().splitlines():
   r=json.loads(line);i=r['frame'];assert i not in ledger;ledger[i]=r
 shots=plan['shots'];n=len(shots);assert sorted(ledger)==list(range(n))
 audio=json.loads(Path('media/work/'+name+'.json').read_text())
 assert audio['frames']==n and audio['inputs'][take]==digest(take)
 assert audio['sha256']==digest('media/work/'+name+'.wav')
 tick=0;rows=[]
 for i,x in enumerate(shots):
  r=ledger[i];rows.append(r)
  assert r['source']==x['source']==take and r['index']==x['index']==tick
  if not blocks:assert x['wrist']==plan['wrist_mount_deg']
  assert not r['detached']and r['tube_end']<.0002 and r['angle']<.0002 and r['axis']<.0002
  assert not r['arm_intersections']and r['reach']>0. and min(r['limits'])>.055
  assert r['floor']>-.012 and r['ankle']<.006
  if final:assert digest(root/f'frame_{i:05d}.png')==r['sha256']
  tick+=x['rate']
 hits=[(t,k)for t in range(1,shots[-1]['index']+1)for k in (4,9)if z[t,k,13]>.5 and z[t-1,k,13]<.5]
 sounded=[]
 for s in audio['events']:
  assert s['event']=='foot'
  i=s['frame'];t=s['index'];k=s['body']
  assert i>=1 and shots[i-1]['index']<t<=shots[i]['index']
  pose=shots[i-1]
  exact=(i-1+(t-pose['index'])/pose['rate'])/30.
  assert abs(exact-s['time_s'])<1e-6 and (t,k)in hits
  sounded.append((t,k))
 skipped=[(t,k)for t,k in hits if (t,k)not in sounded]
 print('CONTACTS',len(hits),'SOUNDS',len(sounded),'ignored',skipped)
 # A single sound covers the initial two-boot placement. Ignore contact
 # chatter if that boot was already supported in the previous four ticks.
 for t,k in skipped:
  if t==1:assert blocks or any(a==t for a,b in sounded)
  else:assert np.any(z[max(0,t-4):t,k,13]>.5) and -z[t-1,k,9]<.5
 report=dict(plan=digest(plan_file),plan_file=plan_file,source=digest(source),physics_ticks=len(z)-1,identical=True,
  frame_count=n,real_time=sum(x['rate']==4 for x in shots),quarter_speed=sum(x['rate']==1 for x in shots),
  hashes_verified=final,foot_sounds=len(sounded),contact_onsets=len(hits),skipped=skipped,
  contacts=[{'index':i,'body':k}for i,k in sounded],global_wrist_deg=plan.get('wrist_mount_deg'),
  closest_frame_edge=min(min(r['limits'])for r in rows),loosest_hose=max(r['tube_end']for r in rows),
  minimum_floor_m=min(r['floor']for r in rows),ankle_join_error_m=max(r['ankle']for r in rows),
  detached=sum(r['detached']for r in rows),hand_intersections=sum(r['arm_intersections']for r in rows))
 if blocks:
  from start_screen import examine
  report['start']=examine(plan,rows)
 if final:
  verify('media/'+name+'.mp4',n,audio=True)
  report['movie']=digest('media/'+name+'.mp4')
  assert json.loads(Path('media/'+name+'.json').read_text())['sha256']==report['movie']
 path=Path('checks')/(name+('-final.json'if final else '-prescreen.json'))
 path.write_text(json.dumps(report,indent=2)+'\n')
 print('PASS',path,'no detached panels or arm collisions',n,'frames')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--final',action='store_true');p.add_argument('--plan-file',default='plans/sprint.json');p.add_argument('--name',default='sprint');check(**vars(p.parse_args()))
