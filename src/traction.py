"""Walking on a surface whose grip changes without an input to the policy.

The underlying walking task, cadence, sensors and strength are unchanged.
The floor material alone changes at two unpredictable times. Store it
with each command for an independent replay, never in the observation.
"""
import numpy as np
import train,rollout
from body import Batch,HULL,rest
from env import Walk,sense,command,reward_walk
from memory import Actor,SequenceAgent

def material(normal,coef):
    # Jolt 5.6 combines the two materials by geometric mean. The nominal
    # boot friction equals the world's original floor friction.
    return (np.square(coef)/normal).astype('f')

class Surface(Walk):
    def __init__(self,n,seed,threads,horizon):
        assert HULL=='grip'
        self.floor=np.zeros((n,horizon+1),'f')
        self.index=np.arange(n)
        super().__init__(n,seed,threads,horizon)
    def reset(self,dead):
        super().reset(dead)
        ids=self.index[dead];n=len(ids)
        if not n:return
        rng=self.rng;u=self.level
        normal=self.b.floor_friction[dead]
        self.floor[ids]=normal[:,None]
        # The two patch schedules are independent of cadence and of the
        # commanded action. Some attempts have no change at all.
        t=np.arange(self.horizon+1)
        for fraction in (.12,.49):
            at=rng.integers(round(fraction*self.horizon),round((fraction+.19)*self.horizon),n)
            length=rng.integers(15,round(31+u*26),n)
            # Log sampling keeps difficult low-grip contacts in the batch.
            mu=np.exp(rng.uniform(np.log(.145-.131*u),np.log(.43-.26*u),n)).astype('f')
            active=(t>=at[:,None])&(t<(at+length)[:,None])&(rng.random(n)[:,None]<.86)
            self.floor[ids]=np.where(active,material(normal,mu)[:,None],self.floor[ids])
    def step(self,act):
        before=self.target;goal=command(before,act)
        self.b.traction(self.floor[self.index,self.ct])
        push=np.zeros((self.n,3),'f')
        hits=(self.ct>24)&(self.rng.random(self.n)<.009)
        push[hits,:2]=self.rng.uniform(-11.,11.,(hits.sum(),2))*self.level
        z=self.b.advance(goal,push)
        self.target=goal;self.ct+=1;self.phase+=self.freq*(2*np.pi/30.)
        obs,r=sense(z,self.target,self.speed,self.phase)
        reward,failed=reward_walk(z,obs,r,before,self.target-before,self.level)
        # Speed, slip and progress are measured from the actual body.
        support=z[:,[4,9],13]
        loss=(np.minimum(1.,r[:,8:10]**2)*support).sum(1)
        reward+=.083*np.exp(-4.*(self.speed+r[:,4])**2)-.086*loss-.19*failed
        ended=failed|(self.ct>=self.limit)
        numbers=(int(ended.sum()),int(failed.sum()),self.ct[ended].sum(),-z[ended,0,1].sum(),
            -r[:,4].mean(),r[:,10:12].max(1).mean(),support.sum(1).mean(),z[:,0,2].mean())
        if ended.any():
            self.reset(ended)
            obs[ended]=sense(self.b.out[ended],self.target[ended],self.speed[ended],self.phase[ended])[0]
        return obs,reward,ended,numbers

def trials(n,seed,band=(.055,.125),shove=0.,steps=240):
    assert steps>=224
    c,v,ph=rollout.conditions(n,seed,low=.54,high=.72)
    rng=np.random.default_rng(seed+271)
    base=c[:,0];floor=np.repeat(base[:,None],steps+1,axis=1)
    kick=np.zeros((n,steps+1,3),'f')
    for k,start in enumerate((43,136)):
        onset=rng.integers(start,start+26,n)
        length=rng.integers(28,59,n)
        mu=rng.uniform(*band,n).astype('f')
        direction=rng.uniform(0.,2*np.pi,n)
        if not band[1]:continue
        for j in range(n):
            floor[j,onset[j]+1:onset[j]+length[j]+1]=material(base[j],mu[j])
            if k==1:
                kick[j,onset[j]+9,:2]=shove*np.array([np.cos(direction[j]),np.sin(direction[j])])
    return c,v,ph,floor,kick

def solve_policy(actor,inputs,threads=4,clear=False,iterations=16,corrections=5):
    assert HULL=='grip'
    c,v,ph,floor,kick=inputs
    ph=ph.copy()
    n,frames=floor.shape
    phase0=ph.copy();q=rest(n);step=2*np.pi/30.*(.69+.27*v)
    recurrent=isinstance(actor,Actor)
    if recurrent:hid=actor.initial(n)
    data={}
    def save(t,**pairs):
        for k,a in pairs.items():
            if k not in data:data[k]=np.empty((n,frames,*a.shape[1:]),a.dtype)
            data[k][:,t]=a
    with Batch(n,threads,iterations,corrections) as b:
        z=b.reset(c,q);o,r=sense(z,q,v,ph)
        save(0,state=z,info=r,desired=q,clock=ph,readings=np.zeros_like(o),raw=np.zeros_like(q))
        if recurrent:save(0,memory=hid.swapaxes(0,1))
        for t in range(1,frames):
            if recurrent:
                raw,hid=actor.step(o,hid,clear)
                save(t,memory=hid.swapaxes(0,1))
            else:raw=actor.call(o)
            q=command(q,raw);b.traction(floor[:,t])
            z=b.advance(q,kick[:,t]);ph+=step
            prev=o;o,r=sense(z,q,v,ph)
            save(t,state=z,info=r,desired=q,clock=ph,readings=prev,raw=raw)
    data.update(config=c,phase0=phase0,speed=v,geometry=np.array([HULL]*n),
        settings=np.tile([30,120,iterations,corrections],(n,1)),impulse=kick,
        floor_friction=floor,mode=np.zeros((n,frames),'i'),clear=np.full(n,clear))
    return data

def validate(actor,stage=1.):
    inputs=trials(24,16435,(.015,.092),9.)
    b=solve_policy(actor,inputs)
    rows=[]
    for j in range(24):
        rec=rollout.metrics(rollout.episode(b,j))
        score=4.*rec['success']+rec['finish']+.39*rec['metres']-.4*rec['lateral']-3.3*rec['stance_drift']
        rows.append([rec['success'],rec['finish'],rec['metres'],rec['lateral'],rec['stance_drift'],score])
    return np.mean(rows,axis=0)

def configure(parser):
    parser.add_argument('--width',type=int,default=16)
    parser.add_argument('--controller',choices=('trace','instant','original'),default='trace')
def policy(args):
    if args.controller=='original':return train.Agent(args.seed)
    return SequenceAgent(args.seed,args.width,args.controller=='trace')
if __name__=='__main__':
    train.Walk=Surface;train.validate=validate
    train.valid_columns='success finish distance sideways drift score';train.rating=lambda r:r[-1]
    train.main(configure,policy)
