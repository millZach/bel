"""Small, reproducible, rank-based covariance search over neural policy weights."""
import numpy as np
class Evolution:
 def __init__(self,center,pop,rng,sigma=.62):
  self.m=np.array(center,dtype='d');n=len(self.m);self.n=n;self.pop=pop;self.rng=rng
  self.sig=float(sigma);self.generation=0
  self.k=max(3,int(.25*pop))
  w=np.log(self.k+.5)-np.log(1+np.arange(self.k));self.w=w/w.sum()
  mu=1./np.sum(self.w**2);self.eff=mu
  self.cc=(4+mu/n)/(n+4+2*mu/n);self.cs=(mu+2)/(n+mu+5)
  self.c1=2./((n+1.3)**2+mu);self.cmu=min(1.-self.c1,2.*(mu-2+1./mu)/((n+2.)**2+mu))
  self.damp=1.+2.*max(0,np.sqrt((mu-1)/(n+1))-1)+self.cs
  self.expected=np.sqrt(n)*(1.-1./(4*n)+1./(21*n**2))
  self.c=np.eye(n);self.path=np.zeros(n);self.ps=np.zeros(n)
 def candidates(self):
  e,u=np.linalg.eigh(self.c);v=np.sqrt(np.maximum(1.e-10,e))
  self.inv=(u/v)@u.T;z=self.rng.standard_normal((self.pop,self.n))
  return self.m+self.sig*((z*v)@u.T)
 def learn(self,x,score):
  self.generation+=1
  idx=np.argsort(-np.asarray(score),kind='stable')[:self.k]
  y=(x[idx]-self.m)/self.sig;step=self.w@y
  self.m+=self.sig*step
  self.ps=(1.-self.cs)*self.ps+np.sqrt(self.cs*(2.-self.cs)*self.eff)*(self.inv@step)
  norm=np.linalg.norm(self.ps)/self.expected
  h=norm/np.sqrt(1.-(1.-self.cs)**(2*self.generation))<1.4+2./(self.n+1.)
  self.path=(1.-self.cc)*self.path+float(h)*np.sqrt(self.cc*(2.-self.cc)*self.eff)*step
  update=np.outer(self.path,self.path)+(1.-float(h))*self.cc*(2.-self.cc)*self.c
  self.c=(1.-self.c1-self.cmu)*self.c+self.c1*update+self.cmu*((self.w*y.T)@y)
  self.c=(self.c+self.c.T)*.5
  self.sig=np.clip(self.sig*np.exp((norm-1)*self.cs/self.damp),.0025,1.24)
 def pack(self):
  return dict(search_m=self.m,search_c=self.c,search_path=self.path,search_ps=self.ps,
         search_sigma=self.sig,search_generation=self.generation)
