"""Finite batch encode of verified six-camera recordings at real time."""
import sys,json,time,csv,hashlib,shutil,subprocess,argparse
from pathlib import Path
from training import render,camera
from mux import digest,verify
from bookmarks import mark,cue_points,confirm
def record(slug,run,title,caption,crf=22,threads=4):
 d,info=camera(run);check=json.loads((d/'checked.json').read_text())
 n=check['per_camera'];assert check['cameras']==len(info['lanes'])==6
 expected=sum(check['sampled_trials']);attempts=Path('checks')/(run+'-attempts.csv')
 with attempts.open()as f:
  records=list(csv.DictReader(f))
 assert len(records)==expected and sum(int(r['steps'])for r in records)==n*6
 directory=Path('media/archive');directory.mkdir(exist_ok=True,parents=True)
 path=directory/(slug+'.mp4');index=path.with_suffix('.json')
 if path.exists()and index.exists():
  saved=json.loads(index.read_text())
  assert saved['run']==run and saved['frames']==n and digest(path)==saved['sha256']
  verify(path,n,1280,720,chapters=True)
  confirm(path,n,saved['bookmarks'])
  assert cue_points(run, n, info['update_steps'], records) == saved['bookmarks'], 'highlight markers changed'
  print('KNOWN',path,n,'frames',flush=True);return
 if path.exists():raise RuntimeError(('Review existing file before replacing',str(path)))
 if shutil.disk_usage('.').free<4*1024**3:raise RuntimeError('Less than 4 GiB of working space')
 print('START',time.strftime('%Y-%m-%d %H:%M:%S'),path,n,'frames',flush=True)
 keys=sorted(set((min(46,n-1),n//2,n-35)))
 render(run,path,title,caption,threads=threads,crf=crf,stills=keys)
 points=cue_points(run,n,info['update_steps'],records)
 packets=mark(path,n,points,title)
 check_video(path,n)
 rows=list(csv.DictReader((d.parent/'history.csv').open()))
 note=dict(run=run,bookmarks=points,packets_sha256=packets,video=path.as_posix(),frames=n,fps=30,title=title,description=caption,
    attempts=attempts.as_posix(),sampled_attempts=expected,worlds=info['worlds'],views=len(info['lanes']),one_based_worlds=[j+1 for j in info['lanes']],
    checksums=digest(d/'index.csv'),verified=True,simulated_seconds_per_lane=n/30.,
    total_decisions=int(rows[-1]['steps']),training_episodes=int(rows[-1]['episodes']),
    training_seconds=float(rows[-1]['seconds']),file_bytes=path.stat().st_size,sha256=digest(path))
 index.write_text(json.dumps(note,indent=2)+'\n')
 print('VERIFIED',run,'frames',n,'sampled attempts',expected,'size',path.stat().st_size,flush=True)
def check_video(path,n):
 verify(path,n,1280,720,chapters=True)
 proc=subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(path),'-map','0:v:0','-fps_mode','passthrough','-progress','pipe:1','-f','null','-'],capture_output=True,text=True,check=True)
 decoded=[int(line.split('=')[1])for line in proc.stdout.splitlines()if line.startswith('frame=')][-1]
 assert decoded==n,(decoded,n)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('manifest');p.add_argument('runs',nargs='*')
 p.add_argument('--crf',type=int,default=22);p.add_argument('--threads',type=int,default=4);opt=p.parse_args()
 entries=[s.split('|') for s in Path(opt.manifest).read_text().splitlines() if s.strip()and not s.startswith('#')]
 assert set(opt.runs).issubset(r[1]for r in entries)
 for row in entries:
  if not opt.runs or row[1] in opt.runs:record(*row,crf=opt.crf,threads=opt.threads)
 print('ARCHIVE COMPLETE',flush=True)
