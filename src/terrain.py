"""Static tile surfaces registered as Jolt floor geometry. Unit metres."""
from body import *
import math
NAMES=['flat','ramp','rough','bars','stairs','mixed']
def route(name='flat',offset=1.,difficulty=1.,rng=None):
 if rng is None:rng=np.random.default_rng(522)
 rows=[];pos=-24.
 def put(length,h,end=None):
  nonlocal pos
  rows.append((pos,pos+length,h,h if end is None else end));pos+=length
 put(offset-pos,0.)
 if name=='ramp':
  n=2.1;peak=n*math.tan(math.radians(6.*difficulty))
  put(n,0.,peak);put(.76,peak);put(n,peak,0.)
 elif name=='rough':
  sizes=rng.uniform(.22,.53,22);height=rng.uniform(-.032,.032,22)*difficulty
  for size,z in zip(sizes,height):put(size,z)
 elif name=='bars':
  for k in range(5):
   put(.145,.062*difficulty);put(rng.uniform(.73,1.04),0.)
 elif name=='stairs':
  inc=.063*difficulty
  for k in range(1,6):put(.51,inc*k)
  put(.64,inc*5)
  for k in range(4,0,-1):put(.51,inc*k)
 elif name=='mixed':
  put(1.44,0.,.141*difficulty);put(.47,.141*difficulty);put(1.44,.141*difficulty,0.)
  put(.46,0.);put(.15,.063*difficulty);put(.81,0.)
  for i in range(8):put(rng.uniform(.25,.39),rng.uniform(-.03,.03)*difficulty)
 elif name!='flat':raise ValueError(name)
 put(60.-pos,0.)
 assert len(rows)<=32
 out=np.zeros((32,4),'f');out[:len(rows)]=np.array(rows,'f');out[len(rows):,0:2]=60.
 return out
def generate(n,rng,name=None,difficulty=1.,offset=None):
 cap=np.broadcast_to(np.asarray(difficulty),(n,))
 return np.array([route(name or rng.choice(NAMES,p=[.10,.20,.21,.18,.16,.15]),offset if offset is not None else rng.uniform(.8,1.45),float(u),rng) for u in cap])
def sample(terrain,d):
 # The number of crossed right edges is the index of the occupied slab.
 d=np.maximum(-23.99,np.minimum(59.99,d))
 idx=(d[:,:,None]>=terrain[:,None,:,1]).sum(2)
 q=terrain[np.arange(len(terrain))[:,None],idx]
 a,b,z,end=np.moveaxis(q,2,0)
 return z+(end-z)*(d-a)/(b-a)
class Scan:
 def __init__(self,ground):self.ground=ground
 def __call__(self,z,yaw=None):
  center=-z[:,0,1];sole=-z[:,[4,9],1]
  loc=np.concatenate([center[:,None],sole,center[:,None]+np.array([.11,.22,.34,.47,.61,.76],'f')],axis=1)
  return sample(self.ground,loc)
def smoke():
 with Batch(3,threads=1,iterations=16,corrections=5) as b:
  flat=route();deck=np.repeat(flat[None],3,0);deck[:,:2,2:4]=np.array([0.,.065,.14])[:,None,None]
  b.terrain(deck);q=rest(3);c=config(3,height=1.34)
  z=b.reset(c,q)
  for j in range(45):z=b.advance(q)
  print('SOLE',z[:,[4,9],14].round(4),'m')
  assert np.max(np.abs(z[:,:,13][:,[4,9]]-1.))<.1
  assert np.max(np.abs(z[:,[4,9],14]-deck[:,0,2,None]))<.006
  print('STATIC',Scan(deck)(z).round(3))
if __name__=='__main__':smoke()
