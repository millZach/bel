"""Metric framing estimates in camera space before opening Blender. Render
logs use the detailed 992 fitted objects for the final framing check."""
from choose_view import *
from framing import projection
from scipy.spatial.transform import Rotation
from functools import lru_cache
def cloud():
 # Conservative body bounds at bone ends, plus actual sole and helmet vertices.
 def ring(x,y,z,a,b,c):
  angle=np.arange(0.,6.28,.32)
  return np.r_[np.stack((a*np.cos(angle),b*np.sin(angle),angle*0.),1),
    np.stack((a*np.cos(angle),angle*0.,c*np.sin(angle)),1),
    np.stack((angle*0.,b*np.cos(angle),c*np.sin(angle)),1)]+[x,y,z]
 with np.load('model/surfaces.npz')as f:
  from scipy.spatial import ConvexHull
  head=f['Head']*.00185+np.array([0.,0.,.4766])
  head=head[ConvexHull(head).vertices]
  chest=f['Thorax']*.00185+np.array([0.,0.,.2398])
  chest=chest[ConvexHull(chest).vertices]
  shapes=[ring(0,-.025,0,.19,.18,.13),np.r_[head,chest]]
  for side in 'RL':
   foot=f['Foot'+side]*.00185
   shapes.extend([ring(0,0,-.1,.126,.106,.15),ring(0,0,0,.091,.112,.093),
      foot[ConvexHull(foot).vertices],ring(0,0,0,.126,.11,.11),
      np.r_[ring(0,0,0,.092,.086,.10),ring(0,0,-.332,.077,.082,.112)]])
 return shapes
@lru_cache(maxsize=20)
def footage(src):return np.load(src)['state']
@lru_cache(maxsize=1)
def surfaces():return cloud()
def bounds(shot,aspect=16/9):
 z=footage(shot['source'])[shot['index']];mat=Rotation.from_quat(z[:,[4,5,6,3]]).as_matrix()
 points=np.concatenate([q@mat[i].T+z[i,:3]for i,q in enumerate(surfaces())])
 pts=projection(points,shot['camera'],aspect)
 return np.r_[pts.min(0),1.-pts.max(0)]
def safe(shots,margin=(.06,.074,.06,.064),aspect=16/9,sigma=6.):
 m=np.array(margin);data=np.array([bounds(s,aspect)for s in shots])
 scale=np.max((.5-data)/(.5-m),axis=1)
 # A short, eased optical pullback, anticipating the largest silhouette.
 r=round(sigma*1.65)
 gain=smooth(np.maximum.reduce([np.pad(scale,r,mode='edge')[j:j+len(scale)]for j in range(2*r+1)]).clip(1.),sigma)
 gain=np.maximum(gain,scale)
 for s,q in zip(shots,gain):s['camera']['height']*=float(q)
 return np.round((.5-(.5-data)/gain[:,None]).min(0),3)
def visual(src,a,b,**kw):
 height=kw.pop('height',2.28);protect=kw.pop('protect',kw.get('kind','full')=='full')
 crop=kw.pop('margin',(.06,.071,.06,.064))
 shots=segment(src,a,b,height=height,**kw)
 if protect:
  m=safe(shots,margin=crop)
  print(src,a,b,len(shots),'bounds',m,'maximum height',round(max(q['camera']['height']for q in shots),2))
 return shots
if __name__=='__main__':
 p=json.loads(Path(sys.argv[1]).read_text());frames=p['shots']
 for tag in set(s.get('tag','') for s in frames):
  group=[(i,f)for i,f in enumerate(frames) if f.get('tag','')==tag]
  data=np.array([bounds(f)for j,f in group])
  print(tag,len(data),data.min(0).round(4),[group[i][0]for i in data.argmin(0)])
