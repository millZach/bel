"""A stationary, staggered four-contact start followed by a learned sprint.

Retest every requested angle at 120 Hz. The initial stance is a static
placement. The timer starts on release, before the first free decision.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import driveout,rollout
from body import HULL,com
from learning import load
from trackmeet import lane,gate,ranges
from verify_batch import solve,power
from rhythm import analyze,writecsv,print_stats
from replay import repeat

def proof(net,b,gain):
    # Regenerate each input, policy result and filtered command independently.
    hold=int(b['hold'][0])
    assert np.all(b['mode'][:,:hold+1]==5) and np.all(b['mode'][:,hold+1:]==0)
    assert (b['desired'][:,:hold+1]==b['desired'][:,:1]).all()
    assert not np.any(b['impulse']) and not np.any(b['config'][:,7:13])
    assert (b['clock'][:, :hold+1] == b['phase0'][:,None]).all()
    for t in range(hold,b['state'].shape[1]-1):
        q=b['desired'][:,t]
        x,h=driveout.cue(b['state'][:,t],q,b['pace'][:,t+1],b['clock'][:,t],t-hold,gain)
        assert np.array_equal(x,b['readings'][:,t+1]) and np.array_equal(h,b['bearing'][:,t+1])
        hz=driveout.freq(b['pace'][:,t+1])
        assert np.array_equal(b['clock'][:,t]+np.float32(2*np.pi/30.)*hz,b['clock'][:,t+1])
        a=net.action(x,t-hold)
        assert np.array_equal(a,b['raw'][:,t+1])
        assert np.array_equal(driveout.servo(q,a),b['desired'][:,t+1])

def opening(z,hold,side):
    k=hold*4; at=z[k]; run=z[k:];wait=z[k-27:k+1]
    assert len(wait)==28
    stagger=float(at[9-5*side,1]-at[4+5*side,1])
    hip=float(at[0,2]-max(at[5,2],at[10,2]))
    drift=float(np.linalg.norm(com(wait)[-1]-com(wait)[0]))
    contact=bool((wait[:,[4,6,9,11],13]>.5).all())
    ready=contact and drift<.002 and hip>0. and stagger>.35
    arm=run[:,[6,11],13]>.5
    # The first release and the last contact differ if a later fall
    # brings a hand back to the track. Keep that return in the veto.
    loaded=arm.any(1)
    final=np.flatnonzero(loaded)
    free=int(final[-1])+1 if len(final) else 0
    release=np.flatnonzero(~loaded)
    lifted=int(release[0]) if len(release) else None
    other=run[:,[0,1,2,3,5,7,8,10],13].max(1)>.5
    clear=bool(free<=28 and not other.any())
    land=[];off=[]
    for leg in (side,1-side):
        j=4+5*leg;step=run[:122,j,13]>.5
        swing=[(a,b) for a,b in ranges(~step) if b-a>=5]
        off.append(swing[0][0] if swing else 122)
        for a,b in swing:
            if b+4>len(step) or not step[b:b+4].all():continue
            if run[a:b,j,14:16].min(1).max()<.012:continue
            land.append((b,leg))
    land.sort()
    rear=bool(len(land)>=2 and land[0][1]!=side and land[1][1]==side and land[0][0]<=75)
    w,x,y,v=run[:,1,3:7].T
    pitch=np.rad2deg(np.arctan2(2*(w*x-y*v),1.-2.*(x*x+y*y)))
    low=float(pitch[18:49].mean())
    far=com(run)[0,1]-com(run)[:,1]
    early=float(far[120])
    lead=bool(off[0]>=off[1]+3 and off[0]<=47 and rear)
    clean=bool(ready and clear and lead and 25.<low<86. and early>1.15)
    return dict(ready=int(ready),four=int(contact),stagger_m=stagger,hip_above_shoulders_m=hip,
        drift_mm=1000.*drift,clear=int(clear),
        release_ms=None if lifted is None else lifted*1000./120.,
        last_hand_contact_ms=float(final[-1]*1000./120.) if len(final) else None,
        hand_returned=int(lifted is not None and len(final)>0 and final[-1]>lifted),
        front_ms=off[0]*1000./120.,rear_ms=off[1]*1000./120.,
        rear_first=int(rear),lead=int(lead),first_strike_ms=land[0][0]*1000./120. if land else None,
        first_second_m=early,lean_150_400ms=low,lean_750ms=float(pitch[90]),clean=int(clean))

def trial(f,z,side,finish,t0):
    hold=int(f['hold'])
    a=opening(z,hold,side)
    go=z[4*hold:];dist=com(go)[0,1]-com(go)[:,1]
    end=gate(dist,100.) if finish else None
    j=hold+24
    clip={k:(v[j:] if v.ndim and len(v)==len(f['state']) else v) for k,v in f.items()}
    line=100.-float(dist[96])
    r=lane(clip,z[j*4:],finish,t0-.8,line)
    g,_=analyze(go,t0,until=end)
    peak=float(abs(go[:None if end is None else int(np.ceil(end*120))+1,0,0]).max())
    strength=power(z,f['config'])
    ok=bool(r['passed'] and peak<=.61 and strength['worst_excess_Nm']<.02)
    result=dict(**a,running=int(r['passed']),lane=int(ok),
        good=int(a['clean'] and ok),speed_mps=r['speed_mps'],mph=r['mph'],peak_1s_mps=r['peak_1s_mps'],
        lateral_m=peak,peak_motor=strength['peak_motor_fraction'],excess_nm=strength['worst_excess_Nm'],
        flight=r['air_share'],cadence=r['cadence_hz'],slip=r['toe_slip_mps'],
        elbow_deg=r['elbow_deg'],swing_deg=r['swing_deg'],tilt_deg=r['tilt_deg'],
        deepest_sole_mm=max(0.,-1000.*float(z[:,[4,9],14:16].min())),
        hip_pitch_near_cap=r['hip_pitch_near_cap'],identical=True)
    for d in (5,10,20,50,100):result['time%d_s'%d]=gate(dist,d)
    return result,g

def test(model,name,n,seed,seconds,top,offset,ramp,hold,gain,iterations,corrections,threads,batch,
         origin,spread,variation,t0,finish,runner=None,begin=1.85,transition=.7):
    meta=dict(locals());meta['geometry']=HULL
    assert HULL in ('outer','landing','cast') and seconds>max(6.,t0+2.) and hold>=8
    d=Path('evaluation')/name;d.mkdir(parents=True,exist_ok=False)
    actor=driveout.Relay(model,runner,begin,transition);side=np.arange(n)%2
    c,q,ph=driveout.starts(n,seed,origin,spread,variation,side)
    rows=[];gait=[];best=-1.e9;low=1.e9
    for j in range(0,n,batch):
        sl=slice(j,min(n,j+batch))
        b=driveout.drive(actor,c[sl],q[sl],ph[sl],top,offset,ramp,hold,round(30*seconds),
                         gain,iterations,corrections,threads)
        proof(actor,b,gain)
        states=solve(b,threads)
        for i,z in enumerate(states):
            idx=i+j;f=rollout.episode(b,i)
            r,g=trial(f,z,side[idx],finish,t0)
            rows.append(dict(id=idx,side=int(side[idx]),**r))
            if g:gait.append(dict(id=idx,good=r['good'],**g))
            def keep(tag):
                rollout.write(d/(tag+'.npz'),b,i,slot=idx,model=model,side=side[idx],
                              gain=gain,offset=offset,ramp=ramp,runner=runner or '',begin=begin,transition=transition,worlds=len(states))
            score=25*r['good']+7*r['clean']+7*r['lane']+r['speed_mps']+r['first_second_m']-r['lateral_m']*.5
            if idx==0:
                assert np.array_equal(repeat(f,True),z)
                keep('first')
            if score>best:
                best=score;keep('best')
            if score<low:
                low=score;keep('low')
        del states,b
    writecsv(d/'trials.csv',rows)
    if gait:writecsv(d/'gait.csv',gait)
    print_stats([r for r in gait if r['good']],name)
    counts={k:sum(r[k] for r in rows) for k in 'ready four clear rear_first lead clean running lane good identical'.split()}
    summary=dict(config=meta,counts=counts,
        model_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(runner).read_bytes()).hexdigest() if runner else None,
        starts_sha256=hashlib.sha256(c.tobytes()+q.tobytes()+ph.tobytes()).hexdigest(),
        commands_checked=n*round(30*seconds)*21, solver_steps_checked=n*(round(30*seconds)+hold)*4)
    print(name,counts)
    for key,valid in [('all',rows),('good',[r for r in rows if r['good']])]:
        if not valid:continue
        means={}
        for field in rows[0]:
            a=[r[field]for r in valid if r[field] is not None]
            if a:means[field]=dict(mean=float(np.mean(a)),max=float(max(a)),min=float(min(a)),n=len(a))
        summary[key]=means
        print(key,' '.join(k+' %.3f'%means[k]['mean']for k in
            'first_second_m lean_150_400ms front_ms rear_ms speed_mps mph time100_s lateral_m'.split()if k in means))
    (d/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('name')
    for k,v in dict(n=48,seed=126553,seconds=13.,top=6.12,offset=4.9,ramp=1.43,hold=21,gain=.18,
        iterations=224,corrections=22,threads=5,batch=12,origin=5.95,spread=.34,variation=1.,t0=3.).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--runner');p.add_argument('--begin',type=float,default=1.85)
    p.add_argument('--transition',type=float,default=.70);p.add_argument('--finish',action='store_true')
    test(**vars(p.parse_args()))
