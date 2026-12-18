"""Check a filmed training episode by re-solving it from the archived commands."""
import sys,json
from body import *
def verify(f):
 assert np.nonzero(f['start'])[0].tolist()==[0]
 z=f['state'];config=f['config'];pose=f['initial']
 assert (f['frame']==np.arange(1,len(z)+1)).all()
 assert np.array_equal(config,np.repeat(config[:1],len(z),axis=0))
 with Batch(1,threads=1,iterations=16,corrections=5)as b:
  if 'terrain' in f:b.terrain(f['terrain'][:1])
  b.reset(config[:1],pose[:1])
  for t in range(len(z)):
   solved=b.advance(f['desired'][t:t+1],f['impulse'][t:t+1])
   assert np.array_equal(z[t],solved[0]),(t,np.max(abs(z[t]-solved[0])))
 print('MATCH',str(f['source']),int(f['lane'])+1,int(f['trial'][0]),len(z),'frames, no intervening resets')
if __name__=='__main__':
 for path in sys.argv[1:]:
  with np.load(path)as f:verify(dict(f))
