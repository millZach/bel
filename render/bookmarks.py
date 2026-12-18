"""Add searchable training updates and highlight markers without re-encoding."""
from pathlib import Path
import json,csv,subprocess,os,hashlib
def cue_points(run,n,period,rows):
 # Target one stop every 60-120 seconds. Keep timestamps in original ticks.
 spacing=max(1,round(2460./period/10))*10
 marks={i*period:f'Update {i+1}'for i in range(0,n//period,spacing)}
 marks[0]='Opening trials'
 plans = [Path('plans/volume1.txt'), Path('plans/volume2.txt')]
 for line in (s for p in plans if p.is_file() for s in p.read_text(encoding='utf8').splitlines() if s.strip()):
  experiment,cam,trial,skip,size,topic,description,_=line.split('|')
  if experiment!=run:continue
  row=next(r for r in rows if r['camera']==cam and r['trial']==trial)
  fr=int(row['frame']);assert int(skip)>=0 and int(size)>0 and fr+int(skip)+int(size)<=int(row['end'])
  for i in list(marks):
   if i!=0 and marks[i].startswith('Update ') and abs(i-fr)<300:del marks[i]
  marks[fr]=f"{topic} · World {int(row['world']):03d} · Try {trial}"
 return [dict(frame=f,title=marks[f],update=1+f//period)for f in sorted(marks)]
def escape(name):
 for c in ('\\','=', ';','#'):name=name.replace(c,'\\'+c)
 return name
def measured(path):
 rec=subprocess.run(['ffprobe','-v','error','-show_chapters','-of','json',str(path)],capture_output=True,check=True)
 return json.loads(rec.stdout)['chapters']
def confirm(path,n,marks):
 ch=measured(path)
 assert len(ch)==len(marks) and marks[0]['frame']==0
 for i,(a,b) in enumerate(zip(ch,marks)):
  end=n if i+1==len(marks)else marks[i+1]['frame']
  assert abs(float(a['start_time'])*30-b['frame'])<.05 and abs(float(a['end_time'])*30-end)<.05,(a,b)
  assert a['tags']['title']==b['title']
def stream_hash(path):
 info=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(path),'-map','0:v:0','-codec:v','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True)
 return info.stdout.decode().strip().split('=')[-1]
def mark(path,n,marks,title):
 lines=[';FFMETADATA1','title='+escape('Bel · '+title),'album=First Light · Training archive']
 for i,a in enumerate(marks):
  end=n if i+1==len(marks) else marks[i+1]['frame']
  lines+=['[CHAPTER]','TIMEBASE=1/30','START='+str(a['frame']),'END='+str(end),'title='+escape(a['title'])]
 tmp=path.with_suffix('.markers.mp4')
 args=['ffmpeg','-hide_banner','-v','error','-y','-i',str(path),'-f','ffmetadata','-i','pipe:0','-map','0:v:0','-map_metadata','1','-map_chapters','1','-c:v','copy','-movflags','+faststart',str(tmp)]
 subprocess.run(args,input=('\n'.join(lines)+'\n').encode(),check=True)
 confirm(tmp,n,marks)
 code=stream_hash(path);assert len(code)==64 and code==stream_hash(tmp)
 os.replace(tmp,path);return code
