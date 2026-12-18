"""Small on-policy reinforcement learner for the offline training bench.

A shared actor evaluates the measured state and its reflection, with the limb
outputs exchanged. This enforces left/right symmetry even before any updates.
Gradients are explicit. No pretrained network, demonstration or motion clip.
"""
import os,ctypes as C,math
import numpy as np
from env import ROOT,MOTOR_MIRROR,MOTOR_SIGN,OBS_MIRROR,OBS_SIGN
# Optional BLAS acceleration from the machine's installed NumPy cache.
sgemm=None
local=ROOT/'local/blas.so'
if local.is_file() and not os.getenv('FL_NUMPY_ONLY'):
 bl=C.CDLL(str(local));sgemm=bl.scipy_cblas_sgemm64_
 bl.scipy_openblas_set_num_threads64_(C.c_int64(1))
 sgemm.argtypes=[C.c_int]*3+[C.c_int64]*3+[C.c_float,C.c_void_p,C.c_int64,C.c_void_p,C.c_int64,C.c_float,C.c_void_p,C.c_int64]
 sgemm.restype=None
def mm(a,b,ta=False,tb=False):
 if sgemm is None:return (a.T if ta else a)@(b.T if tb else b)
 m,k=a.shape[::-1] if ta else a.shape
 j,n=b.shape[::-1] if tb else b.shape
 assert k==j and a.dtype==b.dtype==np.float32
 if not a.flags.c_contiguous:a=np.ascontiguousarray(a)
 if not b.flags.c_contiguous:b=np.ascontiguousarray(b)
 c=np.empty((m,n),'f')
 sgemm(101,112 if ta else 111,112 if tb else 111,m,n,k,1.,a.ctypes.data,a.shape[1],b.ctypes.data,b.shape[1],0.,c.ctypes.data,n)
 return c
def flip(x,p=OBS_MIRROR,s=OBS_SIGN):return np.take(x,p,axis=1)*s
def turn(y):return flip(y,MOTOR_MIRROR,MOTOR_SIGN)
def avg(z):
 n=len(z)//2
 return .5*(z[:n]+turn(z[n:]))
class Net:
 def __init__(self,dims,seed,gain=1.,symmetric=False):
  self.dims=tuple(dims);self.sym=symmetric
  self.p=[];rng=np.random.default_rng(seed)
  for j,(a,b) in enumerate(zip(dims,dims[1:])):
   std=(gain if j==len(dims)-2 else 1.32)/math.sqrt(a)
   self.p.extend([rng.standard_normal((a,b),dtype='f')*std,np.zeros(b,'f')])
  self.m=[np.zeros_like(p) for p in self.p];self.v=[p.copy() for p in self.m];self.it=0
 def call(self,x,grad=False):
  z=np.vstack((x,flip(x))) if self.sym else x
  tape=[z]
  for i in range(0,len(self.p),2):
   z=mm(z,self.p[i]);z+=self.p[i+1]
   if i+2<len(self.p):np.tanh(z,out=z)
   tape.append(z)
  if grad:self.tape=tape
  return avg(z) if self.sym else z
 def grads(self,g):
  if self.sym:g=np.vstack((.5*g,.5*turn(g)))
  out=[None]*len(self.p)
  for j in range(len(self.p)//2-1,-1,-1):
   x=self.tape[j]
   out[2*j]=mm(x,g,ta=True);out[2*j+1]=g.sum(0)
   if j:g=mm(g,self.p[2*j],tb=True)*(1.-x*x)
  return out
 def apply(self,g,lr,cap=1.):
  self.it+=1
  norm=math.sqrt(sum(float(np.sum(k*k)) for k in g))
  if not np.isfinite(norm):raise FloatingPointError('non-finite gradient')
  factor=min(1.,cap/(norm+1e-9))
  a=lr*math.sqrt(1.-.999**self.it)/(1.-.9**self.it)
  for x,p,m,v in zip(g,self.p,self.m,self.v):
   x*=factor
   m*=.9;m+=.1*x;v*=.999;v+=.001*x*x
   p-=a*m/(np.sqrt(v)+1.e-7)
  return norm
 def dump(self,key):
  dic={key+'size':self.dims,key+'iter':self.it}
  for prefix,arr in (('p',self.p),('m',self.m),('v',self.v)):
   for i,x in enumerate(arr):dic[key+prefix+str(i)]=x
  return dic
 def restore(self,key,src,optim=True):
  for prefix,arr in (('p',self.p),('m',self.m),('v',self.v)):
   if not optim and prefix!='p':continue
   for i,x in enumerate(arr):x[:]=src[key+prefix+str(i)]
  if optim:self.it=int(src[key+'iter'])
def load(path):
 with np.load(path) as src:
  if 'memory_version' in src:
   from memory import Actor
   return Actor.read(src)
  if 'fw_version' in src:
   from nerve import Fly
   return Fly.read(src)
  net=Net(src['asize'].tolist(),0,symmetric=True);net.restore('a',src,False)
  return net
def gae(rew,ended,values,last,gamma=.983,lam=.942):
 ga=np.zeros_like(last);adv=np.empty_like(rew);value=last
 for t in range(len(rew)-1,-1,-1):
  ga=rew[t]-values[t]+gamma*(~ended[t])*(value+lam*ga)
  adv[t]=ga;value=values[t]
 ret=adv+values
 adv=(adv-adv.mean())/(1.e-5+adv.std())
 return adv,ret
class Agent:
 def __init__(self,seed=51,h=(96,80)):
  self.a=Net([128,*h,21],seed,.035,True);self.v=Net([128,*h,1],seed+1,.64)
  self.lr=.00052;self.vlr=.0017;self.clip=.2;self.kl=.017;self.maxlr=.001
  self.rng=np.random.default_rng(seed+2)
 def update(self,rollout,end,sd,epochs=4,batch=768,gamma=.983,lam=.942):
  X,A,M,R,D=rollout;n=len(R)*R.shape[1]
  vals=self.v.call(X.reshape(n,128)).reshape(R.shape)
  boot=self.v.call(end).ravel()
  adv,ret=gae(R,D,vals,boot,gamma,lam)
  quality=1.-np.var(vals-ret)/(ret.var()+1.e-5)
  X=X.reshape(n,128);A=A.reshape(n,21);M=M.reshape(n,21)
  adv=adv.ravel();ret=ret.ravel()
  stats=[]
  invvar=1./(sd*sd)
  learn=True
  for epoch in range(epochs):
   perm=self.rng.permutation(n)
   for j in range(0,n,batch):
    idx=perm[j:j+batch];x=X[idx];b=len(x)
    if learn:
     mu=self.a.call(x,True);old=M[idx];draw=A[idx];q=adv[idx]
     err=draw-mu
     df=(mu-old)
     lr=np.sum((draw-old+err)*df*invvar,1)*.5
     ratio=np.exp(np.clip(lr,-12.,12.))
     clipped=((q>=0)&(ratio>1.+self.clip))|((q<0)&(ratio<1.-self.clip))
     lossder=np.where(clipped,0.,-q*ratio)
     g=lossder[:,None]*err*invvar+.02*(mu-np.clip(mu,-1.95,1.95))
     if hasattr(self,"regularize"):g+=self.regularize(x,mu)
     kl=float(.5*np.mean(np.sum(df*df*invvar,1)))
     norm=self.a.apply(self.a.grads(g/b),self.lr,1.)
     stats.append((kl,clipped.mean(),norm))
     if kl>self.kl*2.8:learn=False
    value=self.v.call(x,True)[:,0]
    self.v.apply(self.v.grads((np.clip(value-ret[idx],-2.,2.)/b)[:,None]),self.vlr,1.)
  kl,frac,norm=np.mean(stats,0)
  if not learn or kl>self.kl*1.16:self.lr=max(.000015,self.lr*.79)
  elif kl<self.kl*.70:self.lr=min(self.maxlr,self.lr*1.075)
  return np.array([quality,kl,frac,norm,self.lr,len(stats)])
 def save(self,path,it,steps,sd,level):
  temp=path.with_suffix('.part.npz')
  np.savez(temp,**self.a.dump('a'),**self.v.dump('v'),lr=self.lr,update=it,steps=steps,std=sd,level=level)
  temp.replace(path)
 def restore(self,path,optim=True):
  with np.load(path) as src:
   self.a.restore('a',src,optim);self.v.restore('v',src,optim)
   if optim:self.lr=float(src['lr'])
   return int(src['update']),int(src['steps']),np.array(src['std']),float(src['level'])
