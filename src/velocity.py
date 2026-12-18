"""Extend the top end while retaining the original motor power and arm drive.
No target poses or root corrections. Speeds are requests, never imposed.
"""
import numpy as np
import relay,sprint,train,rollout
from course import evaluate
from env import Batch,rest,BASE,SCALE
from relay import Elastic,servo,observe

def freq(v):
    return (relay.freq(v)+.114*np.clip(v-6.33,0.,1.25)).astype('f')

class Runner(relay.Speed):
    def __init__(self,n,seed=30,threads=6,horizon=264):
        self.n=n;self.b=Batch(n,threads,32,7);self.rng=np.random.default_rng(seed);self.horizon=horizon
        self.level=0.;self.phase=np.zeros(n,'f');self.v=self.phase.copy()
        self.cap=self.phase.copy();self.slope=self.phase.copy()
        self.ct=np.zeros(n,'i');self.limit=self.ct.copy();self.target=rest(n);self.time=self.ct.copy()
        self.reset(np.ones(n,bool))
    def reset(self,mask):
        super().reset(mask)
        count=mask.sum()
        if count:
            u=min(1.,1.23*self.level)
            self.cap[mask]=self.rng.uniform(5.16+.86*u,6.42+1.61*u,count)
            self.slope[mask]=self.rng.uniform(1.26,1.93+.43*u,count)
            self.time[mask]=self.rng.integers(2,14,count)

def fitness(z,o,r,last,change,u):
    score,bad=relay.force(z,o,r,last,change,u)
    v=o[:,0];forward=-r[:,4];err=v-forward
    fast=np.clip((v-3.33)/1.57,0.,1.)
    boot=z[:,[4,9],13]
    rear=z[:,[4,9],1]-z[:,0:1,1]
    late=boot*np.clip((rear-.22)*3.,0.,1.)
    recovery=(1.-boot)*np.clip((rear-.12)*4.,0.,1.)
    heel=np.clip((z[:,[4,9],2]-.36)*3.44,0.,1.)
    forward_motion=np.clip(forward-3.2,-1.,v-3.12)
    lift=np.clip(r[:,5]/.97,0.,1.)
    swing=np.abs(z[:,9,1]-z[:,4,1])
    air=(boot.sum(1)==0)*(.51+.49*np.clip(r[:,10:12].min(1)/.035,0.,1.))
    score_extra=3.8*forward_motion+3.1*np.exp(-1.24*err**2)+1.32*np.exp(-.45*err**2)
    score_extra+=2.65*air+1.82*late.max(1)*lift+.94*(recovery*heel).max(1)
    score_extra+=.83*np.clip(swing-.58,-.34,.59)+.95*np.exp(-24.*np.square(o[:,10]+.186))
    cost=.88*np.sum(boot*np.minimum(1.,r[:,8:10]**2),1)+1.67*np.minimum(.82,np.abs(r[:,3]))**2
    cost+=.88*np.maximum(0.,np.abs(z[:,0,0])-.13)**2+.37*np.maximum(0.,np.abs(r[:,5])-1.27)**2
    cost+=.045*np.square(change/SCALE).mean(1)+.95*(boot.sum(1)==2)
    return (score+.1*fast*(score_extra-np.minimum(cost,2.8))).astype('f'),bad

def validate(actor,stage=1.):
    n=18;c,_,ph=rollout.conditions(n,63852)
    top=np.linspace(5.68,7.62,n,dtype='f')
    t=np.arange(311,dtype='f')/30.
    speed=np.minimum(top[None,:],.61+1.62*np.maximum(0.,t-.38)[:,None]).astype('f')
    b=evaluate(actor,c,speed,np.zeros_like(speed),ph,4,False,servo,observe,freq,iterations=32,corrections=7)
    rows=[]
    for i in range(n):
        q=rollout.episode(b,i)
        m=relay.merit(q)
        flight=sprint.assess(q)['flight_share']
        lat=float(np.max(np.abs(q['state'][:,0,0])))
        m[-1]=m[0]*(m[-1]+2.9*m[1]+1.88*m[2]+np.clip(flight*3.4,0.,1.)-.52*lat)
        rows.append(m)
    return np.mean(rows,axis=0)

if __name__=='__main__':
    relay.register()
    sprint.observe=observe;sprint.freq=freq;sprint.fitness=fitness
    train.Walk=Runner;train.Agent=Elastic;train.validate=validate
    train.main()
