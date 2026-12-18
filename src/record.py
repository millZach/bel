"""Record the training floor. No camera, file operation or viewer influences physics.
Usage: python3 -B src/record.py stand RUN [other training options]
"""
from pathlib import Path
import sys,os,json,importlib,runpy,time,hashlib
import numpy as np
import body
class Camera:
 def __init__(self,name,lanes,h,batch):
  d=body.ROOT/'runs'/name/'camera'
  d.mkdir(exist_ok=False)
  self.lanes=np.linspace(0,batch.n-1,lanes,dtype=int)
  body.capture_lanes=self.lanes;body.capture_total=batch.n
  self.neural=[];self.ground=[];self.floor=[]
  self.n=batch.n;self.count=0;self.h=h;self.d=d
  self.buffer=[];self.episode=np.zeros(lanes,'i')
  self.boundary=np.zeros(lanes,bool);self.init=np.zeros((lanes,14),'f')
  self.initial=np.zeros((lanes,21),'f');self.step=np.zeros(lanes,'i')
  self.file=(d/'index.csv').open('w',buffering=1);self.file.write('file,first,last,frames,episodes,sha256\n')
  (d/'slate.json').write_text(json.dumps(dict(run=name,worlds=self.n,lanes=self.lanes.tolist(),fps=30,body=getattr(body,'HULL','stride'),update_steps=h,
    settings=[30,batch.hz,batch.iterations,batch.corrections],
    capture='End of each motor interval before any training reset. First frame after a reset marked as a new trial.'),indent=2)+'\n')
 def cut(self,c,q,mask):
  l=self.lanes;cut=np.ones(len(l),bool) if mask is None else mask[l]!=0
  self.boundary|=cut;self.episode+=cut;self.step[cut]=0
  self.init[cut]=(c if c is not None else body.config(self.n))[l[cut]]
  self.initial[cut]=(q if q is not None else body.rest(self.n))[l[cut]]
 def shoot(self,z,p,k,ticks):
  l=self.lanes;self.step+=1;self.count+=1
  if getattr(body,'observe_flight',False):
   fired,mean=body.network_state
   self.neural.append((fired,mean,body.network_draw))
  self.buffer.append((z[l],p[l] if p is not None else np.full_like(self.initial,np.nan),
    k[l] if k is not None else np.zeros((len(l),3),'f'),self.episode.copy(),self.boundary.copy(),self.step.copy(),self.init.copy(),self.initial.copy(),ticks))
  self.boundary[:]=False
  if len(self.buffer)>=self.h*20:self.flush()
 def flush(self):
  if not self.buffer:return
  n=len(self.buffer);a=self.count-n;path=self.d/f'{a:07d}.npz'
  arrays=dict(zip('state desired impulse trial start frame config initial ticks'.split(),map(np.array,zip(*self.buffer))))
  if self.ground:
   assert len(self.ground)==n
   arrays['terrain']=np.array(self.ground);self.ground.clear()
  if self.floor:
   assert len(self.floor)==n
   arrays['floor_friction']=np.array(self.floor);self.floor.clear()
  if self.neural:
   assert len(self.neural)==n
   arrays.update(dict(zip(('spikes','prediction','exploratory'),map(np.array,zip(*self.neural)))))
   self.neural.clear()
  pack=np.savez_compressed if os.getenv('FL_PACK')=='1' else np.savez
  pack(path,**arrays)
  self.file.write(f'{path.name},{a},{self.count-1},{n},{int(self.episode.sum())},{hashlib.sha256(path.read_bytes()).hexdigest()}\n')
  self.buffer.clear()
 def close(self):self.flush();self.file.close()
def main():
 mod=sys.argv.pop(1);name=sys.argv[1]
 def arg(key,default):
  return int(sys.argv[sys.argv.index(key)+1]) if key in sys.argv else default
 h=arg('--h',36 if mod in ('train','train_fly','nav','sprint','hike') else 48);n=arg('--n',192);lanes=min(n,int(os.environ.get('FILM_LANES',6)))
 active=[]
 class Recorder(body.Batch):
  def __init__(self,*args,**kw):
   super().__init__(*args,**kw)
   self.cam=None
   if not active and self.n==n:
    self.cam=Camera(name,lanes,h,self);active.append(self.cam)
  def reset(self,cfg=None,start=None,mask=None):
   z=super().reset(cfg,start,mask)
   if self.cam:self.cam.cut(cfg,start,mask)
   return z
  def advance(self,targets=None,impulse=None,ticks=4):
   z=super().advance(targets,impulse,ticks)
   if self.cam:
    if hasattr(self,'ground'):self.cam.ground.append(self.ground[self.cam.lanes])
    if hasattr(self,'floor_friction'):self.cam.floor.append(self.floor_friction[self.cam.lanes])
    self.cam.shoot(z,targets,impulse,ticks)
   return z
 body.Batch=Recorder
 try:runpy.run_module(mod,run_name='__main__')
 finally:
  for c in active:
   c.close();print('CAMERA',c.count,'frames per lane',c.lanes,'episodes',c.episode)
if __name__=='__main__':main()
