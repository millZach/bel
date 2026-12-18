"""Verify a filmed, stationary four-point start and the fitted hand supports."""
from pathlib import Path
import json
import numpy as np
from replay import repeat
from starts import proof,trial
from driveout import Relay,starts,drive
from body import com,HULL

def examine(plan,rows):
    f=dict(np.load(plan['source']))
    network=Relay(str(f['model']),str(f['runner']) or None,float(f['begin']),float(f['transition']))
    # Recreate the exact cohort and BLAS layout, including the same row
    # index for each world. Check the result against the filmed trial.
    args=json.loads(Path(plan['source']).with_name('report.json').read_text())['config']
    assert args.get('geometry','outer')==HULL
    m=int(args['batch']);i=int(f['slot']);start=i//m*m
    c,q,ph=starts(args['n'],args['seed'],args['origin'],args['spread'],args['variation'],np.arange(args['n'])%2)
    sl=slice(start,start+m)
    group=drive(network,c[sl],q[sl],ph[sl],args['top'],args['offset'],args['ramp'],args['hold'],
                round(30*args['seconds']),args['gain'],args['iterations'],args['corrections'],1)
    proof(network,group,float(f['gain']))
    for key in group:assert np.array_equal(group[key][i-start],f[key]),key
    z=repeat(f,True)
    record,gait=trial(f,z,int(f['side']),False,3.)
    assert record['good'] and gait and gait['gap_step_ms']<8. and gait['gap_reach_cm']<2.,gait
    k=int(f['hold'])*4
    dist=com(z)[k,1]-com(z)[:,1]
    samples=0;error=0.
    for shot,row in zip(plan['shots'],rows,strict=True):
        t=shot['index']
        assert abs(float(dist[t])-shot['distance_m'])<1.e-6
        a=max(k,t-120)
        actual=120.*(dist[t]-dist[a])/max(1,t-a) if t>k else 0.
        assert abs(actual-shot['speed_mps'])<1.e-5
        if t<=k:
            assert shot['grip']==plan['hand_fit']['grip']and shot['wrist']==plan['hand_fit']['wrist']
            error=max(error,abs(row['gloveR']),abs(row['gloveL']))
            samples+=1
    assert samples==k//4+1 and error<.003
    return dict(release_s=k/120.,stance_frames=samples,worst_glove_mm=1000.*error,
                learned_commands=(len(f['state'])-1-int(f['hold']))*21,
                actor_verified=True,opening=record,gait=gait,grip=plan['hand_fit'])
