"""Exercises integration, surrogate derivative, motor decoder and persistence.
A small artificial wiring matrix is used for unit tests only.
"""
from nerve import *
import sys,tempfile
from learning import load
def probe(fw,seed=38):
 rng=np.random.default_rng(seed);x=rng.standard_normal((7,128),dtype='f')*.37;x[:,0]=.64
 fw.retain=True
 actual=fw.call(x);s=fw.counts;drive=fw.drive
 assert s.shape==(7,2,len(fw.ids))and s.dtype==np.uint8 and np.max(s)<=fw.ticks
 events=spike_times(drive.reshape(-1,len(fw.ids)),fw.offset,fw.ticks)
 assert ((events==1)|(events==0)).all()
 assert np.array_equal(events.sum(0),s.reshape(-1,len(fw.ids)))
 decoded=fw.decode(s);err=np.max(abs(decoded-actual))
 assert err<1e-6,err
 assert np.max(abs(turn(fw.call(flip(x)))-actual))<1e-6
 assert np.var(actual)>.000001
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'test.npz';np.savez(p,**fw.dump('a'))
  again=load(p)
  assert np.array_equal(again.call(x),actual)
 fw.continuous=True
 g=rng.standard_normal((len(x),21),dtype='f')
 fw.call(x,True);der=fw.grads(g)
 mx=0.
 for p,dp in zip(fw.p,der):
  u=rng.standard_normal(p.shape,dtype='f');u/=np.linalg.norm(u)
  scale=.0025
  ref=p.copy();p[:]=ref+scale*u
  a=(fw.call(x)*g).sum(dtype='d')
  p[:]=ref-scale*u;b=(fw.call(x)*g).sum(dtype='d')
  p[:]=ref
  err2=abs(((a-b)/(2*scale))-(u*dp).sum())
  mx=max(err2,mx)
 assert mx<.0003,mx
 fw.continuous=False
 print('PASS',fw.topology,'dimensions',fw.dims,'IF events',events.sum(),'maximum decode error',err,'derivative error',mx)
def small():
 rng=np.random.default_rng(113)
 def w(n,m):return rng.standard_normal((n,m),dtype='f')/np.sqrt(np.float32(n))
 return dict(sizes=[9,15,11],wa=w(9,15),wb=w(15,11),root=np.arange(35),phase=rng.uniform(.04,.96,35).astype('f'),
   sign=np.sign(rng.standard_normal(35)))
if __name__=='__main__':
 circuit=dict(np.load(sys.argv[1])) if len(sys.argv)>1 else small()
 for method in ('measured','shuffled'):probe(Fly(circuit,topology=method))
