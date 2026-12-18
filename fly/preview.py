"""Fast proof of the firing and timing display using the unmodified physics trace."""
from pathlib import Path
import argparse,sys,os,math,json
from panel import *
from training import draw,encode
from rollout import footfalls
def split(f):
 # Hold the frame preceding the selected command during the timing expansion.
 t=72
 return [(j,None)for j in range(1,t)]+[(t,k)for k in range(36)for rep in range(3)]+[(j,None)for j in range(t,len(f['state']))]
def render(out='checks/preview',stills=None):
 d=Path(out);d.mkdir(exist_ok=True,parents=True)
 f=dict(np.load('takes/fly-0120.npz'));g=dict(np.load('fly/circuit.npz'))
 panel=Flight(f,g)
 events=footfalls(f)[0]
 timeline=split(f);n=len(timeline);total=len(f['state'])-1
 thumb=Image.Resampling.LANCZOS
 paper=np.empty((720,1280,4),'uint8')
 if stills is None:
  part=d/'circuit.part.mp4';enc=encode(part,1280,720,30,18,2)
 for j,(i,tick) in enumerate(timeline):
  if stills is not None and j not in stills:continue
  at=i if tick is None else i-1
  move=easing(j/(n-1));focus=easing(j/62.)*(1.-.75*easing((j-219)/114))
  angle=-19.+33.*move
  l=panel.display(i,yaw=angle,pitch=5.2+4.6*move,zoom=1.02+1.17*focus,close=focus,detail=tick)
  l=l.resize((736,720),thumb)
  draw(paper,f['state'][at:at+1],[0],[0],[at],'','',0,0,0,1,at,67.-23.*easing(at/total),True)
  r=Image.fromarray(paper[:,368:912,2::-1].copy())
  ctx=ImageDraw.Draw(r);N=sum(t[0]<=at for t in events);dist=float(f['state'][0,0,1]-f['state'][at,0,1])
  caps(ctx,(32,40),'SIMULATION   /   UPDATE 120',13,TEAL,1.3,560)
  write(ctx,(31,86),'21 motor axes',32,BONE,560)
  write(ctx,(511,85),f'{at/30:.2f} s',19,MIST,500,True,'rs')
  if tick is not None:
   write(ctx,(272,669),'Paused for one decision',21,BONE,520,False,'ms')
  else:
   write(ctx,(27,674),f'{max(0,dist):.2f} m',24,BONE,520,True)
   write(ctx,(514,674),f'{N} steps' if N!=1 else '1 step',24,BONE,520,True,'rs')
  paper[:,:736,:3]=np.asarray(l)[:,:,::-1];paper[:,736:,:3]=np.asarray(r)[:,:,::-1]
  if j==223 or stills is not None:
   Image.fromarray(paper[:,:,2::-1].copy()).save(d/('cover.jpg' if stills is None else f'p{j}.jpg'),quality=93)
  if stills is None:
   enc.stdin.write(paper)
   if j%80==0:print('FRAME',j,n,flush=True)
 if stills is None:
  enc.stdin.close();assert enc.wait()==0
  part.replace(d/'circuit.mp4')
  print('FINISH',n,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stills',nargs='+',type=int)
 render(**vars(p.parse_args()))
