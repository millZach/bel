"""Identical walking trials, opposite brief cues, no cue during the turn."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import recall,rollout,course
from body import com,HULL
from learning import load
from verify_batch import solve,power
from rhythm import writecsv

def run(folder,memory,nav,delays,n,seed,threads):
    assert HULL=='stride'
    d=Path('evaluation')/folder;d.mkdir(parents=True,exist_ok=False)
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    brain=recall.load_cell(memory);actor=load(nav)
    notes=dict(seed=seed,worlds=n,memory=sha(memory),navigation=sha(nav),
        cue_s=.2,seen_from_s=.3,max_training_sequence_s=149/30.,delay_results={})
    rows=[]
    for delay in delays:
        tag=str(int(1000*delay))
        c,v,ph=rollout.conditions(n,seed,low=.55,high=.70)
        prefix=None;answers={}
        for clear in (False,True):
            erased=None
            for side in (-1,1):
                signs=np.full(n,side,'f')
                at,turn,cue,raw,h=recall.steer(brain,signs,delay,clear)
                assert not cue[15:].any() and not turn[:at+1].any()
                speeds=np.broadcast_to(v,turn.shape).copy()
                b=course.evaluate(actor,c,speeds,turn,ph,threads)
                assert not b['impulse'].any() and not b['mode'].any()
                if prefix is None:prefix=b['state'][:,:at+1].copy()
                assert np.array_equal(prefix,b['state'][:,:at+1])
                if clear:
                    if erased is None:erased=b['state'].copy()
                    else:assert np.array_equal(erased,b['state'])
                z=solve(b,threads)
                label=('cleared' if clear else 'kept')+('-negative' if side<0 else '-positive')
                stride=4*at
                answers[label]=[]
                for i,w in enumerate(z):
                    assert power(w,c[i])['worst_excess_Nm']<.02
                    cm=com(w)
                    distance=side*float(cm[-1,0]-cm[stride,0])
                    yaw=float(np.mean(course.heading(w[-48:])))*side
                    struck=bool(w[:,[0,1,2,3,5,6,7,8,10,11],13].any())
                    upright=bool((w[-60:,0,2]>.80).all() and not struck)
                    good=bool(upright and yaw>.76 and distance>1.24)
                    row=dict(id=i,delay_s=delay,erased=int(clear),cue=side,
                            passed=int(good),readout=float(raw[at,i]),uptime=int(upright),
                            signed_travel_m=distance,signed_yaw_rad=yaw,identical_to_go=True,replay=True)
                    rows.append(row);answers[label].append(good)
                # Retain the complete control histories in the private archive.
                path=d/(tag+'-'+label+'.npz')
                np.savez_compressed(path,**b,info_cue=cue.T,recall=raw.T,
                    hidden=h.transpose(1,0,2),go=at,side=side,erased=clear)
                rollout.write(d/(tag+'-'+label+'-first.npz'),b,0,slot=0,go=at,side=side,
                    erased=clear,model=nav,info_cue=cue[:,0],recall=raw[:,0],hidden=h[:,0])
                del b,z
        r={k:int(sum(v))for k,v in answers.items()}
        for kind in ('kept','cleared'):
            r[kind+'_both']=int(sum(x and y for x,y in zip(answers[kind+'-negative'],answers[kind+'-positive'])))
        print('silent delay',delay,'s',r,flush=True)
        notes['delay_results'][tag]=r
        writecsv(d/'responses.csv',rows)
        (d/'report.json').write_text(json.dumps(notes,indent=2)+'\n')
    print('PASS matched movement before release, matched actions after reset, all physics replays')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder')
    p.add_argument('--memory',default='checks/recall-learning/0240.npz')
    p.add_argument('--nav',default='runs/nav01/best.npz')
    p.add_argument('--delays',type=float,nargs='+',default=[.5,3.,10.])
    p.add_argument('--n',type=int,default=24);p.add_argument('--seed',type=int,default=559621)
    p.add_argument('--threads',type=int,default=4)
    run(**vars(p.parse_args()))
