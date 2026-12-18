"""Motor saturation and clock-rate sensitivity on a frozen runner.

To keep the control bandwidth comparable, the command filter coefficient
at 60 Hz has the same decay over 1/30 s. The independent solver is always
120 Hz. The reported gait uses actual solver contacts at that rate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from body import Batch,HULL,NAMES,TORQUE,rest
import rollout,velocity,sprint
from env import BASE,LO,HI,sense
from trackmeet import lane,Guide
from learning import load
from verify_batch import solve,power
from rhythm import analyze,writecsv,print_stats
from replay import repeat

def torque(z,c):
    groups=[(1,3),(2,3),(3,1),(4,2),(5,2),(6,1),(7,3),(8,1),(9,2),(10,2),(11,1)]
    m=np.hstack([z[:,i,16:16+j]for i,j in groups])
    f=abs(m)/(TORQUE*c[1])
    return f

def controls(net,c,ph,v,rate,threads,speedup=1.,gain=.18):
    n=len(c);ticks=120//rate;hz=120
    assert hz==ticks*rate
    reader=Guide(gain,velocity.observe)
    ph=ph.copy();target=rest(n)
    data={}
    def save(t,**pairs):
        for name,a in pairs.items():
            if name not in data:data[name]=np.empty((n,len(v)+1,*a.shape[1:]),a.dtype)
            data[name][:,t]=a
    with Batch(n,threads,224,22) as b:
        z=b.reset(c,target)
        blank=np.zeros(n,'f')
        save(0,state=z,desired=target,pace=blank,raw=np.zeros_like(target),clock=ph,bearing=blank)
        for t,speed in enumerate(v):
            x,_=reader(z,target,speed,ph,None)
            raw=net.call(x)
            if rate==30:target=velocity.servo(target,raw)
            else:
                a=np.float32(1.-(1.-.48)**(30./rate))
                goal=np.clip(BASE+sprint.SPEED_SCALE*np.clip(raw,-2.5,2.5),LO,HI)
                target=target+a*(goal-target)
            z=b.advance(target,ticks=ticks)
            ph+=np.float32(2*np.pi/rate)*velocity.freq(speed)*speedup
            save(t+1,state=z,desired=target,pace=speed,raw=raw,clock=ph,bearing=reader.request[-1])
    data.update(config=c,geometry=np.array([HULL]*n),speed=v[-1],settings=np.tile([rate,120,224,22],(n,1)),
        mode=np.zeros((n,len(v)+1),'i'),impulse=np.zeros((n,len(v)+1,3),'f'))
    return data

def downsample(f,rate):
    sub=rate//30
    periods='state desired pace raw clock bearing mode impulse'.split()
    q={k:(v[::sub] if k in periods else v) for k,v in f.items()}
    q['info']=sense(q['state'],q['desired'],q['pace'],q['clock'])[1]
    return q

def test(path,name,rates,cadence,speed,n,seed,seconds,threads,batch):
    assert HULL=='outer'
    d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
    c,_,ph=rollout.conditions(n,seed)
    net=load(path)
    meta=dict(path=path,speed=speed,seed=seed,seconds=seconds,n=n,tests={})
    for rate in rates:
        for scale in cadence:
            tag=f'{rate}hz-{round(1000*scale)}';rows=[];gait=[];high=[];avg=[]
            for j in range(0,n,batch):
                sl=slice(j,j+batch)
                t=np.arange(round(rate*seconds))/rate
                v=np.broadcast_to(np.minimum(speed,.61+np.maximum(0.,t-.38)*1.42)[:,None],(len(t),len(c[sl]))).astype('f')
                b=controls(net,c[sl],ph[sl],v,rate,threads,scale)
                states=solve(b,threads)
                for i,z in enumerate(states):
                    f=rollout.episode(b,i)
                    if i+j==0:
                        assert np.array_equal(repeat(f,True),z)
                        rollout.write(d/(tag+'-first.npz'),b,i,model=path,slot=i+j,cadence=scale)
                    m=lane(downsample(f,rate),z,t0=6.6)
                    rows.append(dict(id=i+j,**m))
                    if m['passed']:
                        r,_=analyze(z,t0=6.6)
                        if r:gait.append(r)
                        h=torque(z[792:],f['config'])
                        high.append((h>=.98).mean(0));avg.append(h.mean(0))
                del b,states
            writecsv(d/(tag+'.csv'),rows)
            good=[r for r in rows if r['passed']]
            res=dict(rate=rate,cadence=scale,passed=len(good),lane=sum(r['peak_lateral_m']<=.61 for r in good),
                mean_mph=float(np.mean([r['mph']for r in good]))if good else None)
            if good:
                saturation=np.mean(high,0);fractions=np.mean(avg,0)
                res['axis']=[dict(name=k,mean=float(v),near_limit=float(u))for k,u,v in zip(NAMES,saturation,fractions)]
                print_stats(gait,tag)
                print('near limit',[(NAMES[i],round(float(saturation[i]),3))for i in np.argsort(-saturation)[:6]])
            print(tag,'passed',res['passed'],'in lane',res['lane'],'mph',res['mean_mph'],flush=True)
            meta['tests'][tag]=res
            (d/'report.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('name')
    p.add_argument('--rates',nargs='+',type=int,default=[30,60]);p.add_argument('--cadence',nargs='+',type=float,default=[1.])
    for k,v in dict(speed=6.45,n=48,seed=937591,seconds=16.6,threads=5,batch=12).items():
        p.add_argument('--'+k,type=type(v),default=v)
    test(**vars(p.parse_args()))
