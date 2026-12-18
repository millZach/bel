"""Matched extra training for the ordinary sprint brain and a wider actor.

Both policies start with the learned velocity map. Additional neurons see
the sensors at initialization, but start with zero links into the previous
output path. No change to the value network, motors or simulated body.
"""
import numpy as np
from learning import Net
from body import Batch,rest,HULL
import relay,sprint,train,velocity,rollout
from relay import observe,servo
from course import evaluate

class Trainer(relay.Elastic):
    def __init__(self,seed,wide):
        super().__init__(seed)
        if wide:self.a=Net([128,160,128,21],seed,.035,True)
        self.lr=.00011
    def restore(self,path,optim=True):
        with np.load(path)as f:
            if tuple(f['asize'])==self.a.dims:return super().restore(path,optim)
            if optim or tuple(f['asize'])!=(128,96,80,21):raise ValueError('initial actor mismatch')
            self.v.restore('v',f,False)
            for i,dst in enumerate(self.a.p):
                old=f['ap'+str(i)]
                if dst.ndim==2:
                    dst[:,:old.shape[1]]=0.
                    dst[:old.shape[0],:old.shape[1]]=old
                else:dst[:len(old)]=old
            return int(f['update']),int(f['steps']),np.array(f['std']),float(f['level'])

def freq(v):
    return (velocity.freq(v)+.094*np.clip(v-7.12,0.,1.42)).astype('f')

class Fast(velocity.Runner):
    def reset(self,mask):
        super().reset(mask)
        n=mask.sum()
        if n:
            u=min(1.,1.6*self.level)
            self.cap[mask]=self.rng.uniform(6.23+.25*u,7.28+1.15*u,n)
            self.slope[mask]=self.rng.uniform(1.61,2.17+.40*u,n)

def race_reward(z,o,r,last,change,u):
    score,bad=velocity.fitness(z,o,r,last,change,u)
    v=o[:,0];actual=-r[:,4]
    high=np.clip((v-4.65)*.67,0.,1.)
    forward=np.clip(actual-5.6,-1.8,2.67)
    pitch=np.exp(-22.*np.square(o[:,10]+.135))
    boot=z[:,[4,9],13]
    drift=np.minimum(2.,np.square(r[:,8:10]))*boot
    span=np.abs(z[:,4,1]-z[:,9,1])
    reach=np.maximum(.0,np.minimum(span-.75,.60))
    drive=4.92*forward+2.4*pitch+1.09*reach
    drive+=1.56*np.exp(-.45*np.square(actual-v))
    drive-=1.19*drift.sum(1)+1.88*r[:,3]**2+2.13*np.minimum(.66,z[:,0,0]**2)
    return (score+.14*high*drive).astype('f'),bad

def validate(actor,stage=1.):
    n=18;c,_,ph=rollout.conditions(n,549023)
    cap=np.linspace(6.25,7.88,n,dtype='f')
    t=np.arange(312,dtype='f')/30.
    p=np.minimum(cap[None,:],.61+1.54*np.maximum(0.,t-.38)[:,None]).astype('f')
    b=evaluate(actor,c,p,np.zeros_like(p),ph,4,False,servo,observe,freq,iterations=48,corrections=9)
    out=[]
    for i in range(n):
        f=rollout.episode(b,i)
        m=relay.merit(f)
        slip=f['info'][180:,8:10][f['state'][180:,[4,9],13]>.5]
        side=float(abs(f['state'][:,0,0]).max())
        speed=-float(f['info'][180:,4].mean())
        mean=float(np.median(slip)) if len(slip) else 5.
        score=m[2]*(speed+2.-.39*min(side,2.)-.49*mean+.20*np.exp(-.02*(m[5]-7.)**2))
        out.append([m[2],speed,side,m[5],m[3],mean,score])
    return np.mean(out,0)

def extend(parser):parser.add_argument('--wide',action='store_true')
def setup(args):return Trainer(args.seed,args.wide)
if __name__=='__main__':
    if HULL!='landing':raise ValueError('use FL_LAND=1')
    sprint.observe=observe;sprint.freq=freq;sprint.fitness=race_reward
    train.Walk=Fast;train.validate=validate
    train.valid_columns='passed speed side lean elbow slip score'
    train.rating=lambda r:r[-1]
    train.main(extend,setup)
