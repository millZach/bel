"""Build a camera roll from solver samples at 120 Hz, in SI units.
The motor instructions still occur at 30 Hz. Each one spans four solves.
No pose interpolation or displacements are made for slow motion.
"""
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path('tests').resolve()))
from replay import repeat
from coverage import *
from body import com,HULL,up
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def archive(path,target):
 with np.load(path)as s:f=dict(s)
 z=repeat(f,True);assert np.array_equal(z[::4],f['state'])
 j=(np.arange(len(z))+3)//4
 impulse=np.zeros((len(z),3),'f');impulse[1::4]=f['impulse'][1:]
 extra={'terrain':f['terrain']}if 'terrain' in f else{}
 p=Path(target);p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('wb')as fp:
  np.savez_compressed(fp,state=z,desired=f['desired'][j],mode=f['mode'][j],impulse=impulse,
      config=f['config'],geometry=HULL,source=path,hash=sha(path),hz=120,**extra)
 return z
def running(path,label,begin=0):
 saved='takes/'+label+'-120.npz';z=archive(path,saved)
 dist=com(z)[0,1]-com(z)[:,1]
 shots=[];cuts=[];t=begin
 def camera(tag,length,rate=4,start=34,end=58,distance=5.8,height=2.26,elev=5.,lead=.12,offset=-.34,kind='full'):
  nonlocal t
  m=t+length*rate
  assert m<=len(z)
  cams=track(z,yaw=start,height=height,dist=distance,elev=elev,ahead=lead,offset=offset,kind=kind,sigma=21)
  # Yaw and lead move along a smooth optical arc. Tracking uses the
  # filtered physical root and never alters the athlete's trajectory.
  heads=head_center(z);root=z[:,0,:3]
  center=smooth(.62*root+.18*heads+.10*z[:,4,:3]+.10*z[:,9,:3],21)
  idx=np.arange(t,m,rate);ang=np.linspace(0.,np.pi,length)
  views=start+(end-start)*(.5-.5*np.cos(ang))
  cuts.append(dict(tag=tag,start=len(shots),tick=t,length=length,stride=rate))
  part=[]
  for tick,theta in zip(idx,views):
   c=cams[tick];k=int(tick);val=np.deg2rad(theta);right=np.array([np.cos(val),-np.sin(val),0.])
   focus=np.array(c['focus']);focus[0:2]=center[k,:2];focus[1]-=lead
   focus+=offset*right
   c.update(yaw=float(theta),focus=focus.tolist())
   speed=120.*(dist[k]-dist[max(0,k-120)])/max(1,min(120,k))
   part.append(dict(tag=tag,source=saved,index=k,camera=c,pan=.10,speed_mps=float(speed),
       distance_m=float(dist[k]),rate=rate,long_course=True,physical_hz=120))
  if kind=='full':print(tag,safe(part,(.06,.069,.06,.073)))
  shots.extend(part);t=m
 # The cuts preserve time order. Side-on camera for the real 1/4-speed interval.
 camera('start',83,4,27,47,5.85,2.30,4.3,.09,-.365)
 camera('build',67,4,57,72,5.48,2.26,4.,.13,-.27)
 camera('drive',100,1,73,82,5.6,2.21,3.,.10,-.22)
 camera('sprint',66,4,32,52,5.77,2.27,5.,.15,-.23)
 out=Path('plans')/(label+'.json')
 r=dict(fps=30,source=path,source_sha256=sha(path),recording=saved,replay_sha256=sha(saved),shots=shots,cuts=cuts)
 out.write_text(json.dumps(r,indent=1)+'\n')
 print('PLAN',out,'shots',len(shots),'metres',round(float(dist[t-1]),3),'slow ticks',cuts[2]['tick'])
 print('Best speed',round(max(q['speed_mps']for q in shots),3),'m/s')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('label');p.add_argument('--begin',type=int,default=0)
 running(**vars(p.parse_args()))
