"""Master the local score, mux without video loss and decode the whole film."""
from pathlib import Path
import sys,subprocess,re,json,argparse,os
from mux import verify,digest,scan
def run(args):
 p=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-nostats','-threads','2','-filter_threads','1',*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 if p.returncode:raise RuntimeError(p.stderr[-1800:])
 return p
def measure(path):
 result=run(['-i',str(path),'-vn','-af','loudnorm=I=-16:TP=-1.5:LRA=9:print_format=json','-f','null','-'])
 matches=re.findall(r'\{[^{}]*"input_i"[^{}]*\}',result.stderr,re.S);assert matches
 q=json.loads(matches[-1]);return {k:float(q[k])for k in ('input_i','input_tp','input_lra','input_thresh')}
def master(src,file,goal=-16.):
 raw=measure(src);gain=goal-raw['input_i'];peak=-2.25
 trace=[]
 for iteration in range(6):
  limit=10.**(peak/20.)
  chain=f'volume={gain:.4f}dB,aresample=96000,alimiter=limit={limit:.7f}:attack=5:release=95:level=false:latency=true,aresample=48000'
  run(['-loglevel','error','-y','-i',str(src),'-vn','-af',chain,'-c:a','aac','-b:a','256k','-ar','48000','-ac','2',str(file)])
  z=measure(file);trace.append(dict(gain=gain,limiter_dbtp=peak,actual=z))
  if z['input_tp']<=-1.48 and abs(z['input_i']-goal)<.25:break
  gain+=min(2.,goal-z['input_i'])
  if z['input_tp']>-1.5:peak-=(z['input_tp']+1.76)
 assert z['input_tp']<=-1.40 and abs(z['input_i']-goal)<.55,trace
 out=dict(source=src.as_posix(),source_sha256=digest(src),pre_master=raw,target_lufs=goal,passes=trace,final=z,sha256=digest(file))
 file.with_suffix('.mix.json').write_text(json.dumps(out,indent=2)+'\n')
 print('MASTER',file,'LUFS',z['input_i'],'peak',z['input_tp'],'dBTP','range',z['input_lra'],'LU')
 return out
def verify_decode(path):
 q=run(['-v','error','-xerror','-i',str(path),'-map','0:v','-map','0:a','-fps_mode','passthrough','-progress','pipe:1','-f','null','-'])
 counts=[int(k[6:])for k in q.stdout.splitlines()if k.startswith('frame=')]
 assert counts and not q.stderr.strip(),q.stderr
 return counts[-1]
def packets(path):
 z=run(['-v','error','-i',str(path),'-map','0:v:0','-c','copy','-f','hash','-hash','sha256','-'])
 return z.stdout.strip().split('=')[-1]
def final(name,source=None,only_audio=False,width=1920,height=1080):
 directory=Path('media/work');source=source or name
 output=Path('media')/(name+'.mp4')
 music=directory/(name+'.wav');audio=directory/(name+'.m4a')
 mix=master(music,audio)
 if only_audio:return
 video=directory/(source+'.mp4')
 n=json.loads(music.with_suffix('.json').read_text())['frames']
 verify(video,n,width,height)
 tmp=output.with_suffix('.part.mp4')
 run(['-loglevel','error','-y','-i',str(video),'-i',str(audio),'-map','0:v:0','-map','1:a:0','-c','copy','-movflags','+faststart','-metadata','title=First Light | '+name.capitalize(),str(tmp)])
 check=verify(tmp,n,width,height,audio=True);decoded=verify_decode(tmp)
 assert decoded==n
 video_hash=packets(tmp);assert video_hash==packets(video)
 audio_level=measure(tmp);assert audio_level==mix['final']
 sha=digest(tmp);os.replace(tmp,output)
 record=dict(name=name,sha256=sha,source=video.as_posix(),music=audio.as_posix(),video_stream=video_hash,format=check,
  audio=audio_level,complete_decode_frames=decoded)
 output.with_suffix('.json').write_text(json.dumps(record,indent=1)+'\n')
 print('FINISH',output,n,'frames',sha)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--source');p.add_argument('--only-audio',action='store_true');p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);final(**vars(p.parse_args()))
