from body import *
import time,sys,json
def run(n,mode,seed=1,seconds=3.,threads=6):
 rng=np.random.default_rng(seed);b=Batch(n,threads=threads,iterations=16,corrections=5);c=config(n)
 if n>1:c[1:,3:5]=rng.uniform(-.025,.025,(n-1,2))
 q=rest(n)
 b.reset(c,q);samples=[b.out.copy()]
 t0=time.perf_counter()
 for k in range(round(seconds*30)):
  impulse=None
  if mode=='shove' and k==21:
   impulse=np.zeros((n,3),np.float32);impulse[:,1]=-87
  state=b.advance(q if mode!='dead' else None,impulse)
  samples.append(state.copy())
 elapsed=time.perf_counter()-t0;b.close()
 a=np.array(samples)
 np.set_printoptions(precision=4,suppress=True)
 print('TEST',mode,'episodes',n,'physics steps/s',round((len(a)-1)*n*4/elapsed),'finite',np.isfinite(a).all())
 print('time X forward height torso_up boots contacts peak_motor_torque peak_joint_gap')
 for i in [0,1,4,10,20,24,30,36,48,60,90,150,240,300]:
  if i<len(a):
   v=a[i,0];print(round(i/30,2),np.round([v[0,0],-v[0,1],v[0,2],up(v[1]),*v[[4,9],13],abs(v[:,16:19]).max(),v[:,22].max()],4))
 print('Min foot Z',a[:,:,[4,9],14:16].min(),'max gap',a[...,22].max(),'max torque',np.abs(a[...,16:19]).max(),'final up fraction: ',np.mean((a[-1,:,0,2]>.86)&(up(a[-1,:,1])>.72)))
 np.savez_compressed(ROOT/f'checks/{mode}.npz',state=a[:,0],cfg=c[0],q=q[0],mode=mode)
 return a
if __name__=='__main__':
 for k in sys.argv[2:] or ('still','dead','shove'):
  a=run(int(sys.argv[1]),k)
  assert np.isfinite(a).all() and np.all(((a[-1,:,0,2]>.86)&(up(a[-1,:,1])>.72))==(k=='still'))
