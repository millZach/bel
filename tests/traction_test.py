"""Paired traction changes. Policy inputs exclude the ground material.

Rerun all motor commands in fresh worlds and verify every sample. A dry
counterfactual must match the slick trial until the material first changes.
"""
from pathlib import Path
import argparse,json,csv,hashlib
import numpy as np
import traction,rollout
from env import command,sense
from memory import Actor
from learning import load
from verify_batch import solve,power
from replay import repeat
from rhythm import writecsv
from body import up

SCENES={'dry':((0.,0.),0.),'mild':((.18,.32),0.),'slick':((.055,.125),0.),
        'ice':((.014,.050),0.),'shove':((.055,.125),14.)}

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def proof(b,actor,clear):
    n,frames=b['desired'].shape[:2]
    if isinstance(actor,Actor):hid=actor.initial(n)
    for t in range(1,frames):
        q=b['desired'][:,t-1]
        obs,_=sense(b['state'][:,t-1],q,b['speed'],b['clock'][:,t-1])
        assert np.array_equal(obs,b['readings'][:,t])
        if isinstance(actor,Actor):
            raw,hid=actor.step(obs,hid,clear)
            assert np.array_equal(hid.swapaxes(0,1),b['memory'][:,t])
        else:raw=actor.call(obs)
        assert np.array_equal(raw,b['raw'][:,t])
        assert np.array_equal(command(q,raw),b['desired'][:,t])

def measure(f,z):
    r=rollout.metrics(f);p=power(z,f['config'])
    assert p['worst_excess_Nm']<.02 and np.isfinite(z).all()
    slipped=f['floor_friction']<f['config'][0]-.0001
    contact=f['state'][:,[4,9],13]>.5
    slip=f['info'][:,8:10][contact&slipped[:,None]]
    other=(z[:,[0,1,2,3,5,6,7,8,10,11],13]>.5).any(1)
    finish=((z[:,0,2]>.86)&(up(z[:,0])>.72)&(up(z[:,1])>.70)&(~other))[-60:].all()
    start=np.flatnonzero(slipped)
    onset=int(start[0]) if len(start) else -1
    mu=np.sqrt(f['config'][0]*f['floor_friction'])
    return dict(pass_120=int(r['success'] and not other.any() and finish),
        pass_30=r['success'],fall=int(other.any()),torso=int((z[:,[0,1],13]>.5).any()),
        finish=int(finish),velocity=r['velocity'],metres=r['metres'],steps=r['steps'],side=r['lateral'],
        slip=float(slip.mean()) if len(slip) else 0.,drift_mm=float(r['stance_drift']*1000.),
        hip=r['min_hip'],onset=onset,low_mu=float(mu.min()),changed=int(slipped.sum()),
        impulse=float(np.linalg.norm(f['impulse'],axis=1).sum()),command=float(f['speed']),replay=True)

def test(name,models,n,seed,threads,batch,scenes):
    d=Path('evaluation')/name;d.mkdir(parents=True,exist_ok=False)
    summary=dict(n=n,seed=seed,order=scenes,scenarios=SCENES,models={})
    for spec in models:
        title,path=spec.split('=',1);clear=title.endswith('-clear')
        actor=load(path)
        if clear:assert isinstance(actor,Actor) and actor.carry
        model=dict(path=path,sha256=digest(path),clear=clear,tests={})
        summary['models'][title]=model
        dry={}
        for label in scenes:
            inputs=traction.trials(n,seed,*SCENES[label])
            rows=[];miss=False;passed=False
            for j in range(0,n,batch):
                sub=tuple(x[j:j+batch] for x in inputs)
                b=traction.solve_policy(actor,sub,threads,clear)
                proof(b,actor,clear)
                z=solve(b,threads)
                for i,state in enumerate(z):
                    f=rollout.episode(b,i);idx=i+j
                    r=measure(f,state);rows.append(dict(id=idx,**r))
                    t=r['onset']
                    if label=='dry':dry[idx]=(f['state'][:71].copy(),f['desired'][:71].copy())
                    elif idx in dry:
                        a,q=dry[idx]
                        assert 1<t<len(a) and np.array_equal(a[:t],f['state'][:t])
                        assert np.array_equal(q[:t+1],f['desired'][:t+1])
                    def keep(tag):
                        rollout.write(d/f'{title}-{label}-{tag}.npz',b,i,model=path,slot=idx)
                    if idx==0:
                        assert np.array_equal(repeat(f,True),state)
                        keep('first')
                    if not r['pass_120'] and not miss:keep('miss');miss=True
                    if r['pass_120'] and not passed:keep('pass');passed=True
                del z,b
            writecsv(d/f'{title}-{label}.csv',rows)
            score={k:sum(r[k]for r in rows)for k in 'pass_120 pass_30 fall torso finish replay'.split()}
            score['means']={k:float(np.mean([r[k]for r in rows]))for k in 'metres velocity side slip drift_mm steps'.split()}
            model['tests'][label]=score
            print(title,label,score['pass_120'],'of',n,'falls',score['fall'],'mean metres',
                round(score['means']['metres'],3),'slip',round(score['means']['slip'],3),flush=True)
            (d/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    for label in scenes:
        first=None;results={}
        for model in summary['models']:
            with (d/f'{model}-{label}.csv').open()as fp:rows=list(csv.DictReader(fp))
            inputs=[[r[k]for k in 'id onset low_mu changed impulse command'.split()]for r in rows]
            if first is None:first=inputs
            assert first==inputs
            results[model]=np.array([r['pass_120']=='1'for r in rows])
        for a,x in results.items():
            for b,y in results.items():
                if a==b:continue
                summary['models'][a]['tests'][label].setdefault('paired',{})[b]=dict(
                    both=int((x&y).sum()),only_this=int((x&~y).sum()),only_other=int((y&~x).sum()))
    (d/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Verified matched conditions, observations, motor targets and playback.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('models',nargs='+')
    p.add_argument('--n',type=int,default=96);p.add_argument('--seed',type=int,default=684291)
    p.add_argument('--threads',type=int,default=5);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--scenes',nargs='+',choices=list(SCENES),default=list(SCENES))
    test(**vars(p.parse_args()))
