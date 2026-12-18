"""Trace a conventional symmetric actor without modifying its commands.
The plotted nodes use real inputs, tanh activations and raw motor requests.
"""
from pathlib import Path
import numpy as np,json,hashlib,sys
from env import sense,command
from learning import load,turn,flip,mm
def trace(model,x,raw):
 a=load(model)
 if hasattr(a,'ids'):raise ValueError('Use the spike recorder for FlyWire')
 assert a.sym and x.ndim==2 and raw.shape==(len(x),21)
 tapes=[[],[],[],[]];peak=0.
 for obs,target in zip(x,raw):
  action=a.call(obs[None],True)[0]
  peak=max(peak,float(np.max(abs(action-target))))
  for out,layer in zip(tapes,a.tape):out.append(layer)
 assert peak<2e-6,peak
 signals=[np.array(v)for v in tapes]
 assert np.array_equal(signals[0][:,0],x)and np.array_equal(signals[0][:,1],flip(x))
 recover=.5*(signals[-1][:,0]+turn(signals[-1][:,1]))
 assert np.array_equal(recover,raw)
 audit=[]
 for j in range(3):
  u=signals[j];v=signals[j+1];w=a.p[j*2];b=a.p[j*2+1]
  # Independent float64 calculation of each affine layer and nonlinearity.
  predicted=u.astype('d')@w.astype('d')+b.astype('d')
  if j<2:predicted=np.tanh(predicted)
  err=float(np.max(abs(predicted-v)))
  assert err<4.e-6,(j,err)
  audit.append(err)
 return signals,dict(exact_readout=True,frames=len(x),max_error_per_layer=audit,max_raw_error=peak,
   dimensions=a.dims,connections=sum(w.size for w in a.p[::2]),parameters=sum(w.size for w in a.p),
   model=str(model),sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest())
def gather(src,dest):
 with np.load(src)as clip:f=dict(clip)
 name=str(f['policy']);z=f['state'];desired=f['desired']
 assert not f['mode'].any() and float(f.get('noise',0.))==0.
 obs,_=sense(z[:-1],desired[:-1],f['speed'],f['clock'][:-1])
 signals,info=trace(name,obs,f['raw'][1:])
 target=command(desired[:-1],f['raw'][1:])
 assert np.array_equal(target,desired[1:])
 path=Path(dest);path.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(path,source=str(src),policy=name,**{f'layer{i}':p for i,p in enumerate(signals)},combined=f['raw'][1:],desired=target)
 info.update(source=src,exact_commands=True,order='row j is the decision from state j, producing state j+1')
 path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
 print('VERIFIED',path,info)
if __name__=='__main__':gather(*sys.argv[1:])
