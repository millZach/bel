"""Offline catalogue for Bel's recorded training worlds and finished videos.
Read-only on trials. Validate every chunk and index before publishing an entry."""
from pathlib import Path
from collections import defaultdict
import json,csv,hashlib,argparse
def read(path):
 return json.loads(path.read_text(encoding='utf8'))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def clock(n,frames=False):
 assert n>=0
 t=int(n)//30;h,r=divmod(t,3600);m,s=divmod(r,60)
 return f'{h:02d}:{m:02d}:{s:02d}'+(f'.{n%30:02d}'if frames else '')
def table(src):
 with src.open(newline='',encoding='utf8')as f:return list(csv.DictReader(f))
def summary(manifest,verify=False,strict=False,vol=None):
 out=Path('media/archive');out.mkdir(exist_ok=True,parents=True)
 paths=[r.split('|')for r in Path(manifest).read_text(encoding='utf8').splitlines()if r and not r.startswith('#')]
 if vol is not None:paths=paths[:vol]
 assert len(paths)==len({i[1] for i in paths})==len({i[0] for i in paths})
 records=[];playlist=['#EXTM3U'];labels=[];trials=[];files=[];marks=[];bookmarks=[]
 for k,(slug,run,title,note)in enumerate(paths):
  base=Path('runs')/run;d=base/'camera';cfg=read(base/'config.json')
  slate=read(d/'slate.json');check=read(d/'checked.json')
  n=check['per_camera'];lane=[int(f)+1 for f in slate['lanes']]
  history=table(base/'history.csv')[-1]
  assert check['cameras']==len(lane)==6 and slate['fps']==30
  assert n==cfg['updates']*slate['update_steps']==int(history['steps'])//cfg['n']
  assert len(set(lane))==6 and all(1<=l<=cfg['n']for l in lane)
  assert check['verified_checksums'];idx=table(d/'index.csv');end=0
  for r in idx:
   a,b=int(r['first']),int(r['last'])+1
   assert a==end and b-a==int(r['frames'])
   item=d/r['file'];assert item.is_file()
   if verify:assert sha(item)==r['sha256'],item
   files.append(dict(run=run,path=item.as_posix(),sha256=r['sha256'],frames=b-a,bytes=item.stat().st_size))
   end=b
  assert end==n
  attempts=Path('checks')/(run+'-attempts.csv');rows=table(attempts)
  expected=sum(check['sampled_trials']);assert len(rows)==expected
  sequence=[0]*6;local=[0]*6
  for r in rows:
   u=int(r['camera']);l=int(r['world']);a=int(r['frame']);b=int(r['end']);id_=int(r['trial'])
   assert l==lane[u] and 0<=a<b<=n and a==local[u] and b-a==int(r['steps']) and id_==sequence[u]+1
   sequence[u]+=1;local[u]=b
   trials.append(dict(recording=slug,run=run,world=l,trial=id_,timecode=clock(a,True),end_exclusive=clock(b,True),
      first_frame=a,frames=b-a,update=r['update'],last_update=r['last_update'],body_contact=r['hit'],recovered_at=r['regained'],progress_metres=r['forward'],
      hit_timecode=clock(a+int(r['hit']),True) if int(r['hit'])>=0 else '',
      upright_timecode=clock(a+int(r['regained']),True) if int(r['regained'])>=0 else '',
      inverted=r['inverted'],last_in_world=int(b==n)))
  assert all(q==n for q in local) and sequence==check['sampled_trials']
  src='recorded'
  if run in ('walkfilm','risefilm'):
   audit=read(base/'matched.json');assert int(audit['training_rows'])==int(cfg['updates'])
   src='seed replay'
  video=out/(slug+'.mp4');meta=video.with_suffix('.json');mastered=False
  if video.exists() and meta.exists():
   m=read(meta);assert m['run']==run and m['frames']==n and m['checksums']==sha(d/'index.csv')
   assert m['sampled_attempts']==expected and m['verified'] and m['file_bytes']==video.stat().st_size
   if verify:assert m['sha256']==sha(video)
   mastered=True
   for point in m['bookmarks']:
    bookmarks.append(dict(recording=video.name,title=point['title'],update=point['update'],timecode=clock(point['frame'],True),frame=point['frame']))
   playlist.extend([f'#EXTINF:{n/30:.6f},Bel · {title} · {note}',video.name])
  if strict:assert mastered,run
  result=dict(chapter=k+1,run=run,slug=slug,title=title,note=note,source=src,worlds=cfg['n'],cameras=lane,frames=n,
       seconds=n/30.,attempts=expected,episodes=int(history['episodes']),decisions=int(history['steps']),
       history_sha=sha(base/'history.csv'),index_sha=sha(d/'index.csv'),attempts_sha=sha(attempts),
       verified_movie=mastered,mp4=video.name if mastered else None,sha256=m['sha256']if mastered else None)
  records.append(result)
  link=f'[{title}]({video.name})'if mastered else title
  state='Camera data'
  labels.append(f'| {k+1:02d} | {link} | {note} | {clock(n)} | [{expected:,}](../../{attempts.as_posix()}) | [{state}](../../runs/{run}/camera/index.csv) |')
  if run=='rise03':
   r=next(q for q in rows if q['world']=='1' and q['trial']=='95')
   assert int(r['regained'])>0
   marks.append(f'* The first recorded recovery appears in chapter {k+1} at **{clock(int(r["frame"]),True)}**, world 001, attempt 95.')
 title='Bel’s training archive'
 total=sum(r['frames']for r in records);episodes=sum(r['episodes']for r in records)
 complete=sum(int(r['verified_movie'])for r in records)
 coverage=dict(runs=len(records),fps=30,simultaneous_views=6,screen_frames=total,screen_time=clock(total,True),
    world_frames=6*total,world_time=clock(6*total,True),sampled_attempts=len(trials),completed_episodes=episodes,
    decisions=sum(r['decisions']for r in records),mp4_count=complete,bytes=sum(r['bytes']for r in files),chapters=records)
 heading=['# '+title,'',f'**{len(records)} runs  ·  {clock(total)} at real speed  ·  {len(trials):,} recorded attempts**','',
  '[Watch the first 17 runs in 57 seconds](../bel-progress.mp4)  |  [Find an attempt](attempts.csv)  |  [Recording details](coverage.json)','']
 if (out.parent/'bel-30.mp4').is_file() and len(records)>=25:
  heading.extend(['[Bel in 30 seconds](../bel-30.mp4) · First falls to the 100 m finish, with the active network alongside',''])
 if (out.parent/'bel-progress-2.mp4').is_file() and len(records)>17:
  heading.extend(['[Watch the second volume](../bel-progress-2.mp4) · Landings, speed, control and new surfaces',''])
 if complete:
  heading.extend([f'[Play all {complete} available chapters](Bel.m3u8)  |  [Jump points](bookmarks.csv)',''])
 heading+=['Each chapter follows the same six simulation worlds from the start of a run to its end. They are drawn side by side at 30 frames per second. One view represents one robot. A new attempt begins when its counter advances. The first few frames after a reset carry a mint marker. The diagrams use the actual body transforms. Boot contact is mint and other contact is orange.','',
  f'The logs cover {episodes:,} completed training attempts across all parallel worlds. Footage covers six of the 192 worlds in each walking and running experiment and six of the 96 in each aerial experiment. Partial attempts at the end of a recording are included. The recorded footage amounts to {clock(6*total)} when each world is counted separately.','',
  'Chapters 1 and 2 are exact seed reconstructions. The original counters, validation results and the full contents of all 49 checkpoints matched, excluding elapsed time and throughput. Later chapters were captured during training. Each chunk has a SHA-256 digest.','',
  '## Where to start','',*marks,
  '* The first volume includes a separate, more precise sprint test at 00:52. The raw archive preserves the training behavior before that retest.',
  '* Each MP4 has chapter markers for training updates. Markers for featured attempts name the world and trial. In a compatible player, use the chapter menu to find the same attempts that appear in the highlights.',
  '* Timecodes use hours, minutes, seconds and a two-digit frame number at 30 fps. Frame 00 starts each second. Trial numbers start afresh in each world.',
  '* In the attempt table, body_contact and recovered_at count frames from the start of that attempt. A value of -1 means the event was absent. The following timecode columns give the playback position in the whole video. The last trial for a given world can be incomplete.',
  '* The archive flags a return to upright after pelvis or chest contact with at least one boot planted and no other floor contact for 12 consecutive frames. The separate recovery test also requires further walking. Progress is measured along the original forward axis. A turn can give negative progress.',
  '* Prior trials counts completed episodes across all worlds before the current training update. The progress bar tracks training updates.','',
  '## All recordings','',
  '| Run | Chapter | Experiment | Time | Attempts | Source index |','| --- | --- | --- | ---: | ---: | --- |',*labels,'',
  'Use the chapter title to open a completed video. The final column links to the index of the original motion samples. The continuous videos are silent so several hours of footsteps do not obscure the training changes. The highlights have a synthesized soundtrack.','']
 (out/'README.md').write_text('\n'.join(heading),encoding='utf8')
 if complete:(out/'Bel.m3u8').write_text('\n'.join(playlist)+'\n',encoding='utf8')
 (out/'coverage.json').write_text(json.dumps(coverage,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
 for name,vals in [('attempts',trials),('chunks',files),('bookmarks',bookmarks)]:
  if not vals:continue
  with (out/(name+'.csv')).open('w',newline='',encoding='utf8')as fp:
   w=csv.DictWriter(fp,fieldnames=vals[0].keys());w.writeheader();w.writerows(vals)
 print('COVERAGE',json.dumps({k:v for k,v in coverage.items()if k!='chapters'}))
 print(len(files),'motion chunks',('checked'if verify else'indexed'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--manifest',default='plans/training.txt');p.add_argument('--verify',action='store_true')
 p.add_argument('--strict',action='store_true');p.add_argument('--vol',type=int)
 summary(**vars(p.parse_args()))
