"""Frame-exact, color-tagged intermediate encoder and readback tools."""
import os,sys,math,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()
def scan(path):
 proc=subprocess.run(['ffprobe','-v','error','-of','json','-show_entries','stream=codec_name,codec_type,width,height,pix_fmt,avg_frame_rate,start_time,duration,nb_frames,sample_rate,channels:format=duration,size',str(path)],check=True,capture_output=True)
 return json.loads(proc.stdout)
def verify(path,count,w=1920,h=1080,audio=False,chapters=False):
 out=scan(path);items=out['streams'];v=items[0]
 if chapters:
  other=items[1+int(audio):];assert all(x['codec_type']=='data'for x in other)
  items=items[:1+int(audio)]
 assert len(items)==1+int(audio)
 assert v['width']==w and v['height']==h and v['codec_name']=='h264' and v['pix_fmt']=='yuv420p'
 assert int(v['nb_frames'])==count and v['avg_frame_rate']=='30/1' and float(v['start_time'])==0.
 if audio:
  a=items[1]
  assert a['codec_name']=='aac' and abs(float(a['duration'])-count/30.)<.04 and a['sample_rate']=='48000' and a['channels']==2
 return out
class Encode:
 def __init__(self,path,frames,w=1920,h=1080,crf=14,preset='fast',threads=4):
  self.path=path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
  self.tmp=path.with_suffix('.part.mp4');self.count=0;self.expected=frames;self.size=(w,h)
  self.proc=subprocess.Popen(['ffmpeg','-hide_banner','-nostdin','-loglevel','error','-y',
      '-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','pipe:0',
      '-filter_threads','1','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd,format=yuv420p',
      '-codec:v','libx264','-preset',preset,'-threads',str(threads),'-crf',str(crf),'-profile:v','high',
      '-g','60','-pix_fmt','yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
      '-movflags','+faststart','-an',str(self.tmp)],stdin=subprocess.PIPE)
 def write(self,im):
  assert im.size==self.size and im.mode=='RGB'
  self.proc.stdin.write(im.tobytes());self.count+=1
 def finish(self):
  self.proc.stdin.close();assert self.proc.wait()==0
  assert self.count==self.expected
  data=verify(self.tmp,self.count,*self.size)
  os.replace(self.tmp,self.path);return data
def ledger(folder):
 records={}
 for path in sorted(Path(folder).glob('render-*.jsonl')):
  for text in path.read_text().splitlines():
   row=json.loads(text);i=row['frame']
   assert i not in records or records[i]['sha256']==row['sha256']
   records[i]=row
 return records
def frame(folder,index,record):
 name=Path(folder)/f'frame_{index:05d}.png'
 if digest(name)!=record['sha256']:raise ValueError(('Modified frame',name))
 with Image.open(name)as im:return im.convert('RGB')
