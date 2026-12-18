"""Turn the continuous training log into a six-camera synchronized film."""
import os,sys,ctypes as C,csv,subprocess,time,json,argparse
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from read_camera import stream,camera
lib=C.CDLL(str(ROOT/'build/libfloor.so'))
ptr=C.c_void_p;num=C.c_int
lib.board.argtypes=[ptr,num,num,ptr,ptr,ptr,ptr,C.c_char_p,C.c_char_p,*([num]*6),C.c_double,num,ptr,C.c_double]
lib.board.restype=num
def draw(dst,state,lanes,trials,frames,title,label,it,updates,completed,worlds,frame,yaw=64.,clean=False,terrain=None,frame_height=0.):
 state=np.require(state,'f',['C','A'])
 assert state.shape==(len(lanes),12,24) and len(state)in (1,2,4,6)
 a,b,c=(np.require(x,'i',['C','A']) for x in (lanes,trials,frames))
 h,w,c4=dst.shape;assert c4==4 and dst.flags.c_contiguous and dst.dtype==np.uint8
 if terrain is not None:
  terrain=np.require(terrain,'f',['C','A'])
  assert terrain.shape==(len(lanes),32,4)
 err=lib.board(dst.ctypes.data,w,h,state.ctypes.data,a.ctypes.data,b.ctypes.data,c.ctypes.data,
    title.encode(),label.encode(),it,updates,completed,worlds,frame,len(lanes),yaw,int(clean),terrain.ctypes.data if terrain is not None else None,frame_height)
 if err:raise RuntimeError(('cairo',err))
 return dst
def png(dst,path):
 from PIL import Image
 Image.fromarray(dst[:,:,:3][:,:,::-1]).save(path)
def encode(path,w,h,fps,crf,threads,preset='veryfast'):
 options=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr0',
          '-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-filter_threads','1','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
          '-c:v','libx264','-threads',str(threads),'-crf',str(crf),'-preset',preset,'-g','90','-pix_fmt','yuv420p',
          '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','-an',str(path)]
 return subprocess.Popen(options,stdin=subprocess.PIPE)
def render(run,output,title,label,w=1280,h=720,begin=0,end=None,stride=1,crf=20,threads=3,yaw=64.,stills=(),test=False):
 d,info=camera(run);config=json.loads((d.parent/'config.json').read_text());total=config['updates']
 history=[0]+[int(x['episodes']) for x in csv.DictReader((d.parent/'history.csv').open())]
 height=3.45 if config.get('task')in ('jump','flip')else 0.
 H=info['update_steps'];M=len(info['lanes']);lanes=np.array(info['lanes'],'i')
 if end is None:end=H*total
 assert 0<=begin<end<=H*total
 if end==H*total:assert (d/'checked.json').exists()
 dst=np.empty((h,w,4),'uint8');j=0;t0=time.monotonic()
 output=Path(output);output.parent.mkdir(exist_ok=True,parents=True)
 tmp=output.with_suffix('.part.mp4')
 proc=None if test else encode(tmp,w,h,info['fps'],crf,threads)
 for a,b,f in stream(run):
  if b<=begin:continue
  if a>=end:break
  z=f['state'];trials=f['trial'];frames=f['frame']
  ground=f['terrain'] if 'terrain' in f else None
  for i in range(max(a,begin),min(b,end)):
   if (i-begin)%stride:continue
   k=i-a
   draw(dst,z[k],lanes,trials[k],frames[k],title,label,i//H+1,total,history[i//H],info['worlds'],i,yaw,False,ground[k] if ground is not None else None,height)
   if i in stills:png(dst,output.with_name(output.stem+f'_{i:06d}.png'))
   if proc:proc.stdin.write(dst)
   j+=1
  if j%4000<960 or b>=end:print('FRAME',run,j,'of',(end-begin+stride-1)//stride,'speed',round(j/(time.monotonic()-t0),2),flush=True)
 if proc:proc.stdin.close();assert proc.wait()==0
 assert j==(end-begin+stride-1)//stride
 if proc:os.replace(tmp,output)
 print('FINISH',run,j,'frames',round(time.monotonic()-t0,2),'s',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('run');p.add_argument('output');p.add_argument('title');p.add_argument('label')
 p.add_argument('--begin',type=int,default=0);p.add_argument('--end',type=int);p.add_argument('--stride',type=int,default=1)
 p.add_argument('--w',type=int,default=1280);p.add_argument('--h',type=int,default=720)
 p.add_argument('--crf',type=int,default=20);p.add_argument('--threads',type=int,default=3)
 p.add_argument('--yaw',type=float,default=64.);p.add_argument('--stills',type=int,nargs='+',default=[])
 p.add_argument('--test',action='store_true')
 render(**vars(p.parse_args()))
