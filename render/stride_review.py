"""Compare the actual review take against a new run from the same start.
Both panels are unchanged solver samples. Labels report steady-phase means.
"""
from compare_run import Side
from runmeter import *
from rhythm import analyze,summary
class View(Side):
 def __init__(self,path,label,color):
  super().__init__(path,label)
  self.notes,self.events=analyze(self.z,4.)
  self.color=color
  summary(self.notes)
 def panel(self,t,heading):
  draw(self.buf,self.z[t:t+1],[0],[0],[0],'','',0,0,0,1,t,heading,True)
  rgb=Image.fromarray(self.buf[:,302:942,2::-1].copy())
  d=ImageDraw.Draw(rgb)
  bg=(17,22,27);c=self.color;txt=self.notes
  d.rectangle((0,0,639,80),fill=bg)
  write(d,(31,52),self.label,29,c,615)
  v=(self.dist[t]-self.dist[t-120])*2.2369363
  write(d,(606,52),f'{v:.1f} mph',24,BONE,500,True,'rs')
  d.rectangle((0,625,639,699),fill=bg)
  write(d,(33,669),'Avg. step time',21,MIST,510)
  for k,lbl in enumerate('RL'):
   x=271+k*177;on=self.z[t,4+5*k,13]>.5
   value=txt[lbl+'_step_ms']
   disc(d,(x-16,662),6,c if on else(53,68,74))
   write(d,(x,670),lbl,21,c if on else MIST,570,True)
   write(d,(x+131,670),f'{value:.0f} ms',23,BONE,555,True,'rs')
  return rgb
def compare(before,after,output,stills=False):
 d=Path(output);d.mkdir(exist_ok=True,parents=True)
 l=View(before,'Earlier run',BONE);r=View(after,'Revised stride',TEAL)
 for key in ['config','phase0']:assert np.array_equal(l.f[key],r.f[key])
 assert np.array_equal(l.f['state'][0],r.f['state'][0])
 for a in (l,r):
  assert not a.f['impulse'].any()and np.all(up(a.z[:,1])>.51)
 ticks=list(range(480,900,4))+list(range(900,1032))+list(range(1032,1560,4))
 seq=[dict(tick=t,slow=900<=t<1032)for t in ticks];n=len(seq)
 assert max(ticks)<min(len(l.z),len(r.z))
 ids=[18,45,79,104,119,135,149,202,268,301,335,367]
 if not stills:enc=Encode(d/'stride.mp4',n,1280,720,15,'veryfast',2)
 for j,x in enumerate(seq):
  if stills and j not in ids:continue
  img=Image.new('RGB',(1280,720),(17,22,27));out=ImageDraw.Draw(img)
  heading=79.-54.*easing((j-208)/134.)
  for a,k in [(l,0),(r,640)]:img.paste(a.panel(x['tick'],heading),(k,0))
  out.line((639,0,639,685),(52,61,66),2)
  out.rounded_rectangle((544,89,736,130),radius=20,fill=(37,51,54))
  write(out,(640,117),'¼ speed' if x['slow'] else 'Real time',20,TEAL if x['slow']else BONE,600,False,'ms')
  write(out,(640,706),'Same start    /    Physics replay at 120 Hz    /    Dots show foot contact',15,MIST,480,True,'ms')
  if j in ids:img.save(d/f'frame_{j:05d}.png')
  if j==18:img.save(d/'cover.jpg',quality=94)
  if not stills:enc.write(img)
 if not stills:enc.finish()
 (d/'index.json').write_text(json.dumps(dict(before=before,after=after,before_sha=digest(before),after_sha=digest(after),frames=seq,from_seconds=4.,measured=dict(earlier=l.notes,new=r.notes)),indent=1)+'\n')
 print('FINISH',n,'frames')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('before');p.add_argument('after');p.add_argument('output')
 p.add_argument('--stills',action='store_true');compare(**vars(p.parse_args()))
