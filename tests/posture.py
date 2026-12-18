"""Mirror parity of the training loss. The policy file contains the
actual network, with no limbs or poses set by the evaluation code."""
from stride import *
from learning import flip,turn,load
from replay import repeat
import json,sys
from pathlib import Path
def verify_observation():
 net=Form(9361)
 rng=np.random.default_rng(5125)
 x=rng.standard_normal((256,128),dtype='f')
 x[:,0]=rng.uniform(.05,4.,len(x))
 mu=rng.standard_normal((256,21),dtype='f')
 g=net.regularize(x,mu)
 got=net.regularize(flip(x),turn(mu))
 assert np.max(abs(got-turn(g)))<2e-6
 k=np.array([9,10,11,18,19,20])
 assert not np.any(np.delete(g,k,axis=1))
 assert np.mean(abs(net.regularize(x,mu-.03*g)))<np.mean(abs(g))
 assert np.all(np.isfinite(g))
 print('PASS posture, mirror parity and descent')
def motion(path,worlds=None):
 d=dict(np.load(path));a=load(str(d['model']))
 z=d['state'];v=d['pace'][1:];last=d['desired'][:-1]
 o,_=observe(z[:-1],last,v,d['clock'][:-1])
 if str(d.get('style','')) in ('relay','velocity','driveout','capacity'):
  import relay
  from trackmeet import Guide
  control=Guide(float(d.get('guide',0)),relay.observe)
  o,_=control(z[:-1],last,v,d['clock'][:-1],d['bearing'][1:])
  assert np.array_equal(control.request[0],d['bearing'][1:])
 elif float(d.get('guide',0))>0:
  from trackmeet import Guide
  control=Guide(float(d['guide']))
  o,_=control(z[:-1],last,v,d['clock'][:-1],d['bearing'][1:])
  assert np.array_equal(control.request[0],d['bearing'][1:])
 raw=a.call(o)
 err=float(np.max(np.abs(raw-d['raw'][1:])))
 assert err<1e-5,err
 if worlds:
  # Use the original batch size and row to reproduce the exact BLAS
  # reduction order, even across kernels with different tile sizes.
  slot=int(d.get('slot',0))%worlds
  direct=np.stack([a.call(np.repeat(v[None,:],worlds,0))[slot]for v in o])
  assert np.array_equal(direct,d['raw'][1:]),np.max(abs(direct-d['raw'][1:]))
  assert np.array_equal(servo(last,direct),d['desired'][1:])
  print('EXACT',len(direct),'network decisions,',direct.size,'joint commands')
 assert np.array_equal(servo(last,d['raw'][1:]),d['desired'][1:])
 assert not np.any(d['impulse']);assert not np.any(d['mode'])
 assert not hasattr(a,'regularize')
 repeat(d,True)
 print('PASS',path,'steps',len(raw),'largest model error',err,'all setpoints identical')
 print(json.dumps({k:round(v,3)for k,v in diagnostics(d).items()}))
if __name__=='__main__':
 verify_observation()
 for path in sys.argv[1:]:motion(path,int(os.getenv('FL_VERIFY_BATCH','0')))
