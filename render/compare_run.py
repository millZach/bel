"""Paired motor test. Both panels use independent substep replays. The
quarter-speed sequence displays every solve, in order, without interpolation.
"""
from runmeter import *
from stride import diagnostics
class Side:
 def __init__(self,path,label):
  self.path=Path(path);self.f=dict(np.load(path));self.z=repeat(self.f,True)
  self.dist=com(self.z)[0,1]-com(self.z)[:,1]
  self.stats=diagnostics(self.f)
  self.buf=np.empty((700,1244,4),'uint8')
  self.label=label
 def panel(self,t,heading):
  draw(self.buf,self.z[t:t+1],[0],[0],[0],'','',0,0,0,1,t,heading,True)
  rgb=Image.fromarray(self.buf[:,302:942,2::-1].copy())
  d=ImageDraw.Draw(rgb)
  tone=BONE if self.label=='Earlier run'else TEAL
  d.rectangle((0,0,639,80),fill=(19,24,29))
  write(d,(32,52),self.label,30,tone,640)
  v=(self.dist[t]-self.dist[t-120])*2.2369363
  write(d,(608,52),f'{v:.2f} mph',24,BONE,500,True,'rs')
  # 120 Hz check for real boot separation, independent of the unwrapped angles.
  z=self.z[t];feet=z[[4,9],13]>.5
  air=z[:,13].max()<.5 and z[[4,9],14:16].min()>.005
  for k,lbl in [(0,'R'),(1,'L')]:
   x=39+39*k;write(d,(x,135),lbl,16,TEAL if feet[k]else MIST,600,True,'ms')
   disc(d,(x,106),7,TEAL if feet[k]else(68,79,83))
  if air:write(d,(605,119),'In flight',17,TEAL,550,True,'rs')
  # Per-panel values describe 3.2 s to the end of the full trial.
  d.rectangle((0,633,639,699),fill=(19,24,29))
  for x,k,title in [(33,'elbow_bend_deg','Elbow bend'),(332,'shoulder_arc','Arm swing')]:
   write(d,(x,674),title,21,MIST,510)
   write(d,(x+218,675),f'{self.stats[k]:.0f}°',26,tone,610,True,'rs')
  return rgb
def compare(before,after,output,stills=False):
 d=Path(output);d.mkdir(exist_ok=True,parents=True)
 left=Side(before,'Earlier run');right=Side(after,'Arm drive')
 assert np.array_equal(left.f['config'],right.f['config'])
 assert np.array_equal(left.f['state'][0],right.f['state'][0])
 assert np.array_equal(left.f['phase0'],right.f['phase0'])
 for r in (left,right):
  assert not r.f['impulse'].any()
  print(r.label,str(r.f['model']),r.stats)
  assert np.all(up(r.z[:,1])>.51)
 # At 30 fps, use 4 solves per frame in real time and 1 in slow motion.
 timeline=list(range(480,840,4))+list(range(840,1008))+list(range(1008,1440,4))
 seq=[dict(tick=t,slow=840<=t<1008)for t in timeline]
 assert max(timeline)<min(len(left.z),len(right.z))
 n=len(seq);ids=[12,84,114,143,169,214,263,350]
 if not stills:enc=Encode(d/'arms.mp4',n,1280,720,16,'veryfast',2)
 for j,x in enumerate(seq):
  if stills and j not in ids:continue
  img=Image.new('RGB',(1280,720),(19,24,29));out=ImageDraw.Draw(img)
  angle=74.-27.*easing((j-219)/146.)
  for a,k in [(left,0),(right,640)]:img.paste(a.panel(x['tick'],angle),(k,0))
  out.line((639,0,639,699),(52,61,66),2)
  if x['slow']:
   out.rounded_rectangle((549,535,731,577),radius=20,fill=(44,61,63))
   write(out,(640,564),'¼ speed',20,TEAL,600,False,'ms')
  write(out,(640,706),'Same start    /    Physics replay    /    120 Hz',15,MIST,480,True,'ms')
  if j in ids:img.save(d/f'frame_{j:05d}.png')
  if j==12:img.save(d/'cover.jpg',quality=94)
  if not stills:enc.write(img)
 if not stills:enc.finish()
 (d/'index.json').write_text(json.dumps(dict(before=before,after=after,before_sha=digest(before),after_sha=digest(after),frames=seq,measured=dict(earlier=left.stats,new=right.stats)),indent=1)+'\n')
 print('FINISH',n,'frames')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('before');p.add_argument('after');p.add_argument('output')
 p.add_argument('--stills',action='store_true')
 compare(**vars(p.parse_args()))
