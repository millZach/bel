"""A small learned, gated memory alongside Bel's ordinary dense actor.

Every world has two traces, one for each view of the shared policy. The
training loss is differentiated through consecutive decisions before a
minibatch of worlds is shuffled. Episodes reset only their own traces.
"""
import math
import numpy as np
from learning import Net,Agent,mm,flip,turn,avg,gae

def both(x):
    return np.concatenate((x,flip(x)),axis=0)

class Cell(Net):
    def __init__(self,width,seed):
        super().__init__([128,width,21],seed)
        self.width=width
        rng=np.random.default_rng(seed)
        def normal(r,c,scale):return rng.standard_normal((r,c),dtype='f')*np.float32(scale)
        self.p=[normal(128,2*width,.054),normal(width,2*width,.048),
                np.zeros(2*width,'f'),np.zeros((width,21),'f')]
        self.p[1][:,:width]+=.28*np.eye(width,dtype='f')
        self.p[2][width:]=np.linspace(.4,2.4,width,dtype='f')
        self.m=[np.zeros_like(p) for p in self.p];self.v=[t.copy() for t in self.m]
    def initial(self,n):return np.zeros((2,n,self.width),'f')

    def advance(self,drive,previous):
        u=drive+previous@self.p[1]
        c,z=np.split(u,2,axis=-1)
        c=np.tanh(c)
        z=.5+.5*np.tanh(.5*z)
        return c+z*(previous-c),c,z

    def sequence(self,x,h0,cut,carry,grad=False):
        # x[t] is the input before a step. cut[t] is true after its reward.
        # A cut can never erase the action that ended an attempt.
        t,n,_=x.shape;w=self.width
        W,U,b,V=self.p
        prev=h0.reshape(n,w)
        h=np.empty((t,n,w),'f');hist=np.empty_like(h)
        c=np.empty_like(h);z=np.empty_like(h)
        drive=(mm(x.reshape(-1,128),W)+b).reshape(t,n,2*w)
        for j in range(t):
            hist[j]=prev if carry else 0.
            h[j],c[j],z[j]=self.advance(drive[j],hist[j])
            prev=h[j]*(~cut[j,:,None])
        if grad:self.tape=(x,cut,carry,h,hist,c,z)
        return mm(h.reshape(-1,w),V).reshape(t,n,21),prev

    def grads(self,delta):
        x,cut,carry,h,hist,c,z=self.tape
        t,n,w=h.shape
        W,U,b,V=self.p
        g=delta.reshape(-1,21)
        D=mm(g,V,tb=True).reshape(t,n,w)
        dV=mm(h.reshape(-1,w),g,ta=True)
        du=np.empty((t,n,2*w),'f')
        back=np.zeros((n,w),'f')
        for j in range(t-1,-1,-1):
            d=D[j]+back*(~cut[j,:,None]) if carry else D[j]
            du[j,:,:w]=d*(1.-z[j])*(1.-c[j]*c[j])
            du[j,:,w:]=d*(hist[j]-c[j])*z[j]*(1.-z[j])
            if carry:back=d*z[j]+du[j]@U.T
        d=du.reshape(-1,2*w)
        return [mm(x.reshape(-1,128),d,ta=True),mm(hist.reshape(-1,w),d,ta=True),d.sum(0),dV]

class Actor:
    def __init__(self,seed,width=16,carry=True):
        self.base=Net([128,96,80,21],seed,.035,True)
        self.cell=Cell(width,seed+193);self.carry=bool(carry);self.width=width
        self.dims=self.base.dims
    def initial(self,n):return self.cell.initial(n)
    def step(self,x,state,clear=False):
        n=len(x);w=self.width
        assert state.shape==(2,n,w)
        W,U,b,V=self.cell.p
        old=state.reshape(n*2,w) if self.carry and not clear else np.zeros((2*n,w),'f')
        h,_,_=self.cell.advance(mm(both(x),W)+b,old)
        return self.base.call(x)+avg(mm(h,V)),h.reshape(2,n,w)
    def call(self,x,grad=False):
        raise RuntimeError('Use step(x, state) and keep state until the episode ends')
    def sequence(self,x,h0,cut,grad=False):
        t,n,_=x.shape
        data=x.reshape(-1,128)
        paired=both(data).reshape(2,t,n,128).transpose(1,0,2,3).reshape(t,2*n,128)
        mask=np.concatenate((cut,cut),axis=1)
        extra,end=self.cell.sequence(paired,h0,mask,self.carry,grad)
        signal=extra.reshape(t,2,n,21).transpose(1,0,2,3).reshape(2*t*n,21)
        return (self.base.call(data,grad)+avg(signal)).reshape(t,n,21),end.reshape(2,n,self.width)
    def gradients(self,delta):
        t,n,_=delta.shape
        grad=delta.reshape(-1,21)
        pair=.5*np.stack((grad,turn(grad)),axis=0).reshape(2,t,n,21)
        pair=pair.transpose(1,0,2,3).reshape(t,2*n,21)
        return self.base.grads(grad),self.cell.grads(pair)
    def dump(self,key):
        return dict(memory_version=1,memory_width=self.width,memory_carry=int(self.carry),
                    **self.base.dump(key),**self.cell.dump('trace'))
    def restore(self,key,src,optim=True):
        self.base.restore(key,src,optim)
        if 'memory_version' in src:
            assert int(src['memory_version'])==1 and int(src['memory_width'])==self.width
            assert int(src['memory_carry'])==self.carry
            self.cell.restore('trace',src,optim)
    @classmethod
    def read(cls,src):
        a=cls(0,int(src['memory_width']),bool(src['memory_carry']))
        a.restore('a',src,False)
        return a

class SequenceAgent(Agent):
    def __init__(self,seed,width=16,carry=True):
        super().__init__(seed)
        self.a=Actor(seed,width,carry)
        self.state=None;self.lr=.00018;self.maxlr=.00062
    def begin_sequence(self,n):
        if self.state is None:self.state=self.a.initial(n)
        self.h0=self.state.copy()
    def decide(self,x):
        action,self.state=self.a.step(x,self.state)
        return action
    def reset_finished(self,ended):
        self.state[:,ended]=0.
    def update(self,rollout,end,sd,epochs=4,batch=864,gamma=.983,lam=.942):
        X,A,M,R,D=rollout;t,n=R.shape
        vals=self.v.call(X.reshape(-1,128)).reshape(t,n)
        adv,ret=gae(R,D,vals,self.v.call(end).ravel(),gamma,lam)
        quality=1.-np.var(vals-ret)/(ret.var()+1.e-5)
        invvar=1./(sd*sd);stats=[];learn=True
        size=max(1,batch//t)
        for _ in range(epochs):
            perm=self.rng.permutation(n)
            for start in range(0,n,size):
                ids=perm[start:start+size];x=X[:,ids];b=t*len(ids)
                if learn:
                    mu,_=self.a.sequence(x,self.h0[:,ids],D[:,ids],True)
                    draw=A[:,ids];old=M[:,ids];q=adv[:,ids]
                    err=draw-mu;df=mu-old
                    ratio=np.exp(np.clip(.5*np.sum((draw-old+err)*df*invvar,2),-12.,12.))
                    clip=((q>=0)&(ratio>1.+self.clip))|((q<0)&(ratio<1.-self.clip))
                    g=np.where(clip,0.,-q*ratio)[:,:,None]*err*invvar
                    g+=.02*(mu-np.clip(mu,-1.95,1.95))
                    kl=float(.5*np.mean(np.sum(df*df*invvar,2)))
                    dense,cell=self.a.gradients(g/b)
                    dn=self.a.base.apply(dense,self.lr,.85)
                    cn=self.a.cell.apply(cell,self.lr*2.25,.52)
                    stats.append((kl,clip.mean(),math.hypot(dn,cn)))
                    if kl>self.kl*2.8:learn=False
                value=self.v.call(x.reshape(-1,128),True)[:,0]
                dv=np.clip(value-ret[:,ids].reshape(-1),-2.,2.)/b
                self.v.apply(self.v.grads(dv[:,None]),self.vlr,1.)
        kl,frac,norm=np.mean(stats,0)
        if not learn or kl>self.kl*1.16:self.lr=max(.000012,self.lr*.79)
        elif kl<self.kl*.70:self.lr=min(self.maxlr,self.lr*1.075)
        return np.array([quality,kl,frac,norm,self.lr,len(stats)])
