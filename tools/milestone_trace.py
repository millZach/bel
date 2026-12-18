"""Recover the actual hidden values behind each shot of the progress film.

Rows address the decision that produced the displayed state. The first
training sample was logged after a step. All test clips include placement.
Hold and settling frames have no hidden values. In a transfer both actors
are recorded separately and the measured blend combines their outputs.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path('tests').resolve()))
from body import HULL, rest, Batch
from env import sense, command, BASE, Walk
from learning import load, flip, turn
from replay import repeat
from milestones import TRIAL, FALL, RUN, STRIDE, RACE, sha

OUT = Path('takes/bel-30')
PLAN = Path('plans/bel-30.json')
SIZES = (128,96,80,21)


@lru_cache(None)
def actor(path):
    a = load(path)
    assert tuple(a.dims)==SIZES and a.sym
    return a


def infer(name, inputs, row=0):
    a = actor(name)
    y = a.call(inputs, True)[row]
    xy = [p[[row,row+len(inputs)]].copy() for p in a.tape]
    assert np.array_equal(xy[0][1],flip(xy[0][:1])[0])
    back = .5*(xy[-1][0]+turn(xy[-1][1:])[0])
    assert np.array_equal(back,y)
    return name,xy,back


def at(name, inputs, size=1, row=0):
    return infer(name,np.repeat(inputs[None],size,axis=0),row)


def training():
    f=dict(np.load(TRIAL))
    assert int(f['lane'])==0 and (f['trial']==1).all()
    assert np.array_equal(f['at'],np.arange(40))
    # Recover the original sensor values and exploration draws for world 1.
    w=Walk(192,293,1,180)
    rng=np.random.default_rng(284)
    x=w.observe()
    scale=np.array([.65,.73,.62]+[1.,.89,.66,1.,.89,.72,.8,.6,.79]*2,'f')
    assert np.array_equal(w.target[0],f['initial'][0])
    before=w.b.out[0].copy()
    out=[]
    for t in range(40):
        it=t//36+1
        assert int(f['update'][t])==it
        w.level=it/(720*.82)
        sd=scale*(.46+(.215-.46)*it/(720*.96))
        path=f'runs/walkfilm/{it-1:04}.npz'
        net=actor(path)
        a=infer(path,x)
        means=net.call(x)
        assert np.array_equal(a[2],means[0])
        v=means+sd*rng.standard_normal(means.shape,dtype='f')
        q=command(w.target,v)
        assert np.array_equal(q[0],f['desired'][t])
        out.append(([a],0.,v[0].copy(),'exploring'))
        x,_,done,_=w.step(v)
        if t<39:
            assert not done[0] and np.array_equal(w.b.out[0],f['state'][t])
        else:
            assert done[0]
    w.b.close()
    # Match even the final pre-reset pose against four fresh physics ticks.
    with Batch(1,threads=1,iterations=16,corrections=5) as b:
        assert np.array_equal(b.reset(f['config'][:1],f['initial'][:1])[0],before)
        for j in range(40):
            for i in range(4):
                z=b.advance(f['desired'][j:j+1],f['impulse'][j:j+1] if i==0 else None,ticks=1)
            assert np.array_equal(z[0],f['state'][j])
    return f,out,160


def walking(f):
    name=str(f['policy'])
    noise=float(f['noise'])
    rng=np.random.default_rng(int(f['rng_seed']))
    x,_=sense(f['state'][:-1],f['desired'][:-1],f['speed'],f['clock'][:-1])
    out=[None]
    for j,o in enumerate(x,1):
        a=at(name,o)
        raw=a[2].copy()
        if noise:raw+=noise*rng.standard_normal(raw.shape,dtype='f')
        assert np.array_equal(raw,f['raw'][j])
        assert np.array_equal(command(f['desired'][j-1],raw),f['desired'][j])
        out.append(([a],0.,raw,'exploring' if noise else 'walking'))
    return out


def recovery(f):
    from tuning import attempt
    import center
    cfg=json.loads(Path(FALL).with_name('settings.json').read_text())
    name=cfg.pop('recovery')
    sample=attempt(name,**cfg)
    assert int(f['trial'])==0
    for k,x in sample.items():assert np.array_equal(x[0],f[k]),k
    out=[None]
    for j in range(1,len(f['state'])):
        z=f['state'][j-1:j]
        last=f['desired'][j-1:j]
        mode=int(f['mode'][j])
        size=int((sample['mode'][:,j]==mode).sum())
        if mode==1:
            assert np.array_equal(last[0]+cfg['blend']*(BASE-last[0]),f['desired'][j])
            assert not f['raw'][j].any()
            out.append(([],0.,f['raw'][j],'settle'))
            continue
        if mode==2:
            o=center.observe(z,last)[0][0]
            a=at(name,o,size)
            q=center.rate_command(last,a[2][None])
        else:
            assert mode==0
            phase=f['clock'][j-1] if f['mode'][j-1]==0 else f['phase0']
            o=sense(z,last,f['speed'],phase)[0][0]
            a=at('runs/walk01/best.npz',o,size)
            q=command(last,a[2][None])
        assert np.array_equal(a[2],f['raw'][j]),j
        assert np.array_equal(q[0],f['desired'][j]),j
        out.append(([a],0.,a[2],'rising' if mode==2 else 'walking'))
    return out


def running(f,early):
    import sprint,relay
    from trackmeet import Guide
    path=str(f['model'])
    out=[None]
    if early:
        obs=sprint.observe(f['state'][:-1],f['desired'][:-1],f['pace'][1:],f['clock'][:-1])[0]
        size=48
    else:
        guide=Guide(float(f['guide']),relay.observe)
        obs=guide(f['state'][:-1],f['desired'][:-1],f['pace'][1:],f['clock'][:-1],None)[0]
        assert np.array_equal(guide.request[0],f['bearing'][1:])
        size=12
    op=sprint.cmd if early else relay.servo
    for j,o in enumerate(obs,1):
        a=at(path,o,size,int(f['slot'])%size)
        assert np.array_equal(a[2],f['raw'][j]),j
        assert np.array_equal(op(f['desired'][j-1],a[2]),f['desired'][j]),j
        out.append(([a],0.,a[2],'run' if early else 'sprint'))
    return out


def racing(f):
    import driveout
    name=str(f['model'])
    other=str(f['runner'])
    n=int(f['worlds'])
    assert int(f['slot'])==0
    hold=int(f['hold'])
    assert not f['impulse'].any() and (f['mode'][:hold+1]==5).all()
    assert (f['desired'][:hold+1]==f['desired'][0]).all()
    start=float(f['begin'])
    length=float(f['transition'])
    out=[([],0.,f['raw'][k],'set') for k in range(hold+1)]
    for j in range(hold+1,len(f['state'])):
        t=j-hold-1
        o,h=driveout.cue(f['state'][j-1:j],f['desired'][j-1:j],f['pace'][j:j+1],
                         f['clock'][j-1:j],t,float(f['gain']))
        assert np.array_equal(o[0],f['readings'][j])
        assert np.array_equal(h[0],f['bearing'][j])
        if t<=start*30:
            acts=[at(name,o[0],n)]; alpha=0.; raw=acts[0][2]; label='drive'
        elif t>=(start+length)*30:
            acts=[at(other,o[0],n)]; alpha=0.; raw=acts[0][2]; label='sprint'
        else:
            w=np.float32((t/30.-start)/length)
            alpha=np.float32(w*w*(3.-2.*w))
            acts=[at(name,o[0],n),at(other,o[0],n)]
            raw=acts[0][2]*(np.float32(1.)-alpha)+acts[1][2]*alpha
            label='blend'
        assert np.array_equal(raw,f['raw'][j]),j
        assert np.array_equal(driveout.servo(f['desired'][j-1],raw),f['desired'][j])
        out.append((acts,float(alpha),raw,label))
    return out

def save(path, tag, selection):
    if path==TRIAL:
        f, tape, ticks=training()
    else:
        f=dict(np.load(path))
        ticks=len(repeat(f,True))-1
        if path in (RUN,STRIDE):tape=running(f,path==RUN)
        elif path==RACE:tape=racing(f)
        elif path==FALL:tape=recovery(f)
        else:tape=walking(f)
    n=len(selection)
    layers=[np.zeros((n,2,2,size),'f') for size in SIZES]
    coeff=np.zeros((n,2),'f')
    labels=[]
    names=np.full((n,2),'',dtype='U92')
    signal=np.zeros((n,21),'f')
    ix=np.array([x['index'] for x in selection])
    for k,index in enumerate(ix):
        parts, mix, raw, label=tape[index]
        signal[k]=raw
        labels.append(label)
        for j,(name,states,result) in enumerate(parts):
            names[k,j]=name
            coeff[k,j]=1.-mix if j==0 else mix
            for layer,x in zip(layers,states):layer[k,j]=x
    audit={}
    for name in sorted(set(names.ravel())-{''}):
        relevant=names==name
        a=actor(str(name)); peak=[]
        for i in range(3):
            val=layers[i][relevant].astype('d') @ a.p[2*i].astype('d') + a.p[2*i+1].astype('d')
            if i<2:val=np.tanh(val)
            err=float(abs(val-layers[i+1][relevant]).max())
            assert err<.00001,(name,i,err)
            peak.append(err)
        audit[str(name)]=dict(sha256=sha(name),samples=int(relevant.sum()),max_error=peak)
    direct=layers[-1][:,:,0]
    mirrored=turn(layers[-1][:,:,1].reshape(-1,21)).reshape(n,2,21)
    combined=.5*(direct+mirrored)
    expected=(combined*coeff[:,:,None]).sum(1)
    clean=np.array(labels)!='exploring'
    assert np.array_equal(expected[clean],signal[clean])
    out=OUT/(tag+'.npz')
    np.savez_compressed(out,source=path,index=ix,policy=names,mode=labels,alpha=coeff,raw=signal,
        combined=combined,desired=f['desired'][ix],**{f'layer{i}':x for i,x in enumerate(layers)})
    info=dict(frames=n,name=tag,source=path,source_hash=sha(path),trace=out.as_posix(),trace_hash=sha(out),
        models=audit,geometry=HULL,solver_ticks=ticks,mode={m:labels.count(m) for m in sorted(set(labels))})
    out.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(tag,n,'frames, exact motor targets and',ticks,'solver ticks',info['mode'])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    plan=json.loads(PLAN.read_text())
    blocks=list(dict.fromkeys(x['source'] for x in plan['cuts']))
    for path in blocks:
        label=next(c['tag'] for c in plan['cuts'] if c['source']==path)
        key='landing' if path==RACE else 'outer' if path in (FALL,RUN,STRIDE) else 'stride'
        if HULL==key:
            shots=[x for x in plan['shots'] if x['source']==path]
            assert all(c['sha256']==sha(path) for c in plan['cuts'] if c['source']==path)
            save(path,label,shots)


if __name__=='__main__':
    main()
