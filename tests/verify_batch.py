"""Independent, batched, open-loop replay. Every motor target is held over
the solver steps recorded for it. No policy is imported during the solve."""
from body import *
def solve(batch,threads=4):
 n,frames=batch['desired'].shape[:2]
 assert (batch['geometry']==HULL).all()
 assert (batch['settings']==batch['settings'][0]).all()
 fps,hz,it,co=map(int,batch['settings'][0]);sub=hz//fps
 assert sub*fps==hz and (batch['mode']>=0).all()
 out=np.empty((n,(frames-1)*sub+1,12,24),'f')
 with Batch(n,threads,it,co,hz=hz)as b:
  if 'terrain' in batch:b.terrain(batch['terrain'])
  out[:,0]=b.reset(batch['config'],batch['desired'][:,0])
  for j in range(1,frames):
   if 'floor_friction' in batch:b.traction(batch['floor_friction'][:,j])
   for k in range(sub):
    out[:,(j-1)*sub+k+1]=b.advance(batch['desired'][:,j],batch['impulse'][:,j]if not k else None,ticks=1)
 if not np.array_equal(out[:,::sub],batch['state']):
  error=np.abs(out[:,::sub]-batch['state']).max((2,3))
  raise ValueError(('Replay mismatch',np.argwhere(error>0)[:4].tolist(),error.max()))
 return out

def power(z,c):
 # All axis limits are in motor coordinates. Equality within 0.02 N m
 # allows for floating point roundoff in lambda / dt.
 groups=[(1,0,3),(2,3,3),(3,6,1),(4,7,2),(5,9,2),(6,11,1),
         (7,12,3),(8,15,1),(9,16,2),(10,18,2),(11,20,1)]
 tq=np.hstack([z[:,i,16:16+j]for i,a,j in groups])
 cap=TORQUE*c[1]
 return dict(peak_motor_fraction=float(np.max(abs(tq)/cap)),worst_excess_Nm=float(np.maximum(0,abs(tq)-cap).max()))
