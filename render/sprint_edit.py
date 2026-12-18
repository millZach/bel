"""A measured run in the fitted armor. The one slow-motion section uses
every physics solve. The other sections use one of every four solves.
"""
from pathlib import Path
from lettering import *
from mux import ledger,frame,Encode,digest
import sys,time,math,json,numpy as np,argparse
def paint(im,direction='top'):
 W,H=im.size
 a=np.linspace(0.,1.,H)
 g=.50*np.maximum(0.,1.-a/.245)**2+.61*np.maximum(0.,(a-.78)/.22)**2
 mask=Image.fromarray(np.round(g[:,None]*255).astype('uint8')).resize((W,H))
 return Image.composite(Image.new('RGB',im.size,(7,9,12)),im,mask)
def caption(img,r,t,n,title,style=True):
 W,H=img.size
 assert W==1920 and H==1080
 # Subtle lift in the armor midtones. Keep the black point and the highest reflections.
 lut=[round(q+(.077*q*(1.-q/255.)**1.25)) for q in range(256)]
 layer=paint(img.point(lut*3))
 d=ImageDraw.Draw(layer)
 v=max(0.,r['speed_mps'])
 stamp='REAL TIME'if r['rate']==4 else '¼ SPEED'
 speed=f'{v*2.23693629:.1f}'
 caps(d,(75,90),'FIRST LIGHT    /    BEL',21,TEAL,1.8)
 if t<73:
  a=layer.copy();p=ImageDraw.Draw(a)
  write(p,(72,171),'Sprint',63,BONE,615)
  write(p,(76,219),'Neural control  /  21 motor axes',27,BONE,480)
  layer=blend(layer,a,easing((74-t)/14.));d=ImageDraw.Draw(layer)
 if t>18:
  a=layer.copy();p=ImageDraw.Draw(a)
  write(p,(1742,100),speed,55,BONE,595,True,'rs')
  write(p,(1846,100),'mph',34,MIST,510,False,'rs')
  write(p,(1846,149),f'{v:.2f} m/s',27,BONE,545,True,'rs')
  layer=blend(layer,a,easing((t-18)/12.));d=ImageDraw.Draw(layer)
 caps(d,(77,1000),stamp,22,TEAL if r['rate']==1 else BONE,1.78)
 write(d,(1844,1001),f"{max(0.,r['distance_m']):.2f} m",32,BONE,530,True,'rs')
 if r['rate']==1:
  write(d,(78,952),'120 Hz replay',33,BONE,530)
 if t>=n-16:
  layer=blend(layer,Image.new('RGB',img.size,(6,8,10)),easing((t-(n-16))/15.))
 return layer
def edit(label,outname,stills=None,folder=None):
 src=Path('plans')/(label+'.json');plan=json.loads(src.read_text())
 assert digest(plan['source'])==plan['source_sha256']and digest(plan['recording'])==plan['replay_sha256']
 folder=Path(folder or ('frames/'+label));records=ledger(folder)
 shots=plan['shots'];n=len(shots)
 out=Path('checks')/(outname+'-edit');out.mkdir(parents=True,exist_ok=True)
 if stills is None:
  assert set(records)==set(range(n))
  enc=Encode(Path('media/work')/(outname+'.mp4'),n)
 for i,shot in enumerate(shots):
  if stills is not None and i not in stills:continue
  row=records[i];assert row['source']==shot['source']and row['index']==shot['index']
  base=frame(folder,i,row)
  result=caption(base,shot,i,n,plan.get('title','Sprint'))
  if stills is not None or i in(8,38,118,163,176,207,256,299):
   result.save(out/f'frame_{i:05}.png')
  if stills is None:enc.write(result)
  if i%60==0:print('EDIT',i,flush=True)
 if stills is None:enc.finish()
 print('FINISH',outname,stills or n)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('outname')
 p.add_argument('--stills',nargs='+',type=int);p.add_argument('--folder');edit(**vars(p.parse_args()))
