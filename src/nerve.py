"""Policy with a measured ascending -> central -> descending FlyWire circuit.
A pair of trainable interfaces surrounds fixed, signed anatomical weights.
Counts are genuine outputs of the model, not a visual effect.
"""
from pathlib import Path
import os
import numpy as np
import body
from learning import Net,Agent,mm,avg,flip,turn
def rewire(b,sign,seed):
 rng=np.random.default_rng(seed)
 idx=np.arange(len(b))
 # Reassign only within sign to preserve outgoing polarity, edge counts and
 # the distribution of synaptic weights presented to every output neuron.
 for s in (-1,1):
  j=np.nonzero(sign==s)[0];idx[j]=rng.permutation(j)
 return b[idx].copy(),idx
def fire(v,offset,ticks,continuous=False):
 # Constant input over a decision bin. An ideal integrate-and-fire unit
 # adds nonnegative drive on each microstep and subtracts one at threshold.
 # Summing all threshold crossings analytically is exact for this model.
 x=np.tanh(v)
 if continuous:return x,x
 count=np.floor(np.float32(.5*ticks)*(1.+x)+offset)
 return count*np.float32(2./ticks)-1.,x
def spike_times(rate,offset,ticks):
 # The reporter can recover individual microstep events for fixed drive.
 phases=np.arange(ticks+1,dtype='f').reshape((ticks+1,)+(1,)*rate.ndim)
 return np.diff(np.floor(offset+phases*rate),axis=0).astype('uint8')
class Fly(Net):
 def __init__(self,circuit,seed=284,ticks=12,topology='measured',swap_seed=1447):
  self.dims=(128,*[int(i) for i in circuit['sizes']],21)
  self.sym=True
  _,ni,nh,no,_=self.dims
  wa,wb=(np.ascontiguousarray(circuit[x],dtype='f')for x in ['wa','wb'])
  assert wa.shape==(ni,nh)and wb.shape==(nh,no)
  self.ticks=ticks;self.topology=topology;self.swap_seed=swap_seed
  self.ids=circuit['root'].copy();self.offset=circuit['phase'].copy();self.sign=circuit['sign'].copy()
  self.phase=np.split(self.offset,[ni,ni+nh])
  self.wa=wa;self.wb=wb;self.shuffle=np.arange(nh)
  if topology=='shuffled':self.wb,self.shuffle=rewire(wb,self.sign[ni:ni+nh],swap_seed)
  if topology not in ('measured','shuffled'):raise ValueError(topology)
  self.gain1=np.float32(1.36);self.gain2=np.float32(1.26)
  rng=np.random.default_rng(seed)
  self.p=[rng.standard_normal((128,ni),dtype='f')*(1.27/np.sqrt(np.float32(128))),np.zeros(ni,'f'),
    rng.standard_normal((no,21),dtype='f')*(.044/np.sqrt(np.float32(no))),np.zeros(21,'f')]
  self.m=[np.zeros_like(p)for p in self.p];self.v=[p.copy()for p in self.m];self.it=0
  self.retain=False;self.continuous=False
 def call(self,x,grad=False):
  z=np.vstack((x,flip(x)))
  i,j,k=self.phase
  u,si=fire(mm(z,self.p[0])+self.p[1],i,self.ticks,self.continuous)
  h,sj=fire(mm(u,self.wa)*self.gain1,j,self.ticks,self.continuous)
  v,sk=fire(mm(h,self.wb)*self.gain2,k,self.ticks,self.continuous)
  out=avg(mm(v,self.p[2])+self.p[3])
  if grad:self.tape=z,si,sj,sk,v
  if not grad and not self.continuous:
   if self.retain:
    self.counts=self.store_spikes(u,h,v)
    self.drive=self.paired(np.hstack((si,sj,sk))*.5+.5)
   if getattr(body,'observe_flight',False) and getattr(body,'capture_total',0)==len(x):
    idx=body.capture_lanes;sel=np.r_[idx,idx+len(x)]
    body.network_state=(self.store_spikes(u[sel],h[sel],v[sel]),out[idx])
  return out
 def paired(self,v):
  n=len(v)//2;return np.stack((v[:n],v[n:]),axis=1)
 def store_spikes(self,u,h,v):
  return self.paired(np.rint((np.hstack((u,h,v))+1.)*np.float32(.5*self.ticks)).astype('uint8'))
 def decode(self,counts):
  # Rebuild the action using only saved descending spike counts and the
  # trainable motor decoder. No hidden activations or walking policy needed.
  y=counts[...,-self.dims[-2]:].astype('f')*np.float32(2./self.ticks)-1.
  y=np.vstack((y[:,0],y[:,1]))
  return avg(mm(y,self.p[2])+self.p[3])
 def grads(self,g):
  z,si,sj,sk,v=self.tape
  deriv=np.vstack((.5*g,.5*turn(g)))
  # Surrogate derivative of the continuous firing rate. Forward passes,
  # including the PPO likelihood ratio, always use the thresholded counts.
  g2=mm(v,deriv,ta=True);b2=deriv.sum(0)
  d=mm(deriv,self.p[2],tb=True)*(1.-sk*sk)*self.gain2
  d=mm(d,self.wb,tb=True)*(1.-sj*sj)*self.gain1
  d=mm(d,self.wa,tb=True)*(1.-si*si)
  return [mm(z,d,ta=True),d.sum(0),g2,b2]
 def dump(self,key):
  values=super().dump(key)
  values.update(fw_version=1,fw_nodes=self.ids,fw_offset=self.offset,fw_sign=self.sign,
                fw_wa=self.wa,fw_wb=self.wb,fw_ticks=self.ticks,fw_topology=self.topology,fw_shuffle=self.shuffle,
                fw_swap_seed=self.swap_seed,fw_gain=np.array([self.gain1,self.gain2],'f'))
  return values
 @classmethod
 def read(cls,src):
  inp=dict(sizes=src['asize'][1:-1],root=src['fw_nodes'],phase=src['fw_offset'],sign=src['fw_sign'],wa=src['fw_wa'],wb=src['fw_wb'])
  obj=cls(inp,ticks=int(src['fw_ticks']))
  obj.topology=str(src['fw_topology']);obj.shuffle=src['fw_shuffle'];obj.swap_seed=int(src['fw_swap_seed'])
  obj.gain1,obj.gain2=src['fw_gain']
  obj.restore('a',src,False)
  return obj
class FlyPPO(Agent):
 def __init__(self,seed):
  super().__init__(seed)
  source=os.getenv('FL_CIRCUIT','fly/circuit.npz')
  with np.load(source,allow_pickle=False) as circuit:
   self.a=Fly(circuit,seed=seed,ticks=int(os.getenv('FL_BINS','12')),topology=os.getenv('FL_TOPOLOGY','measured'))
  print('CIRCUIT',self.a.dims,'mode',self.a.topology,'bins',self.a.ticks,'trainable',sum(x.size for x in self.a.p),'fixed links',np.count_nonzero(self.a.wa)+np.count_nonzero(self.a.wb),flush=True)
