"""Direct-drive sanity check. Verify all signs and isolation from the world."""
from env import *
def main():
 n=len(NAMES)+1
 with Batch(n,threads=2,iterations=16,corrections=5) as b:
  q=rest(n);p=q.copy();p[1:]+=np.eye(n-1,dtype='f')*.13
  z=b.reset(config(n,gravity=0.,height=2.6),q)
  before=com(z).copy();maxgap=0
  for i in range(20):
   z=b.advance(p);maxgap=max(maxgap,z[:,:,22].max())
  after=com(z).copy()
  o,r=sense(z,p,0.,0.);ang=BASE+o[:,28:49]*SCALE
  motion=np.diag(ang[1:]-ang[0])
  drift=np.linalg.norm(after-before,axis=1)
  for a,v in zip(NAMES,motion):print(a,round(float(v),5))
  print('AXES',len(motion),'max error rad',np.max(abs(motion-.13)),'COM drift m',drift.max(),'peak joint error m',maxgap)
  assert np.max(abs(motion-.13))<.01 and drift.max()<1e-5 and maxgap<.004
if __name__=='__main__':main()
