"""Local score for the 900-frame compilation. No samples or external audio."""
from pathlib import Path
import json

import numpy as np

from sonic import Score, SR, time, note, expenv, fade, PI
from mux import digest


def signal_level(plan):
    """A quiet upper voice follows changes in the second hidden layer."""
    sections={}
    for clip in plan['cuts']:
        if clip['source'] in sections:
            continue
        path=Path('takes/bel-30')/clip['tag']
        meta=json.loads(path.with_suffix('.json').read_text())
        assert digest(path.with_suffix('.npz'))==meta['trace_hash']
        with np.load(path.with_suffix('.npz')) as f:
            amp=f['alpha']
            y=f['layer2']
            delta=np.sqrt(np.mean(np.square(np.diff(y,axis=0,prepend=y[:1])),axis=(2,3)))
            delta[(f['policy'] != np.roll(f['policy'],1,axis=0))]=0.
            delta[np.diff(f['index'],prepend=-10)!=1]=0.
            # A soft curve keeps individual strides audible during the sprint.
            value=np.sqrt((delta*amp).sum(1)/.75)
            assert np.all(value <= 1.)
            sections[clip['source']]=dict(zip(f['index'],value))
    result=np.array([sections[r['source']][r['index']] for r in plan['shots']])
    assert result.shape==(900,) and np.isfinite(result).all()
    return result


class Passage(Score):
    def __init__(self,plan):
        frames=[dict(x,pan=.18) for x in plan['shots']]
        super().__init__(frames,'bel-30',129413)
        self.nerve=signal_level(plan)
        self.cuts={q['tag']:q['frame']/30. for q in plan['cuts']}
        self.finish=next(i/30. for i,row in enumerate(frames)
                         if row['tag']=='finish' and row['distance_m'] >= 100.)

    def physical(self):
        super().physical()
        # Keep the short boot hits distinct without masking the quieter
        # walking bars. The large body impacts already carry a low tail.
        self.fx *= .79

    def music_bed(self):
        # Thirty seconds, twenty bars. Let the two impacts and the set
        # position interrupt the pulse before it builds into the finish.
        beat=.375
        chords=[[38,45,53,60,64],[34,41,50,57,62],[41,48,53,60,69],[36,43,52,60,62]]
        movement=[0,1,2,3,0,1,2,3,1,1,3,0,1,2,3,0,1,3,0,0]
        melody=[[69,72,76,74,81],[69,74,77,76,74],[72,76,81,76,79],[67,74,76,72,67]]
        for k,which in enumerate(movement[:18]):
            strength=.66 if k<3 else .77 if k<11 else .86
            if k==9:continue
            self.chord(1.5*k,3. if k==8 else 1.5,chords[which],strength)
        self.chord(27.,2.33,[38,45,53,60,62],.91)
        for j in range(72):
            s=j*beat
            k,r=divmod(j,4)
            chord=movement[k]
            y=melody[chord]
            n=y[r]-12
            weight=float(self.nerve[round(30*s)])
            if (k<3 and r in (1,3)) or k==9 or j in (60,61):
                continue
            grow=float(fade(s,1.,9.))* .44+float(fade(s,14.2,18.))*.56
            side=-.37 if r%2 else .31
            self.ring(s+.012,note(n),(.030 if r==0 else .018)*(.70+.43*grow),side,.265,.011,True)
            # The bright overtone depends on the measured state change.
            self.ring(s+.014,note(n+12), .023*weight,-.42,.125,.007,True)
            if r==3 and k%2:
                self.ring(s+.50*beat,note(y[4]-12),.018,-side,.11,.012,True)
            if r in (0,2) or k>=11:
                t=time(.76)
                bass=note(chords[chord][0]-12)
                phi=2.*PI*(bass*t+.24*np.sin(2.*PI*1.6*t))
                self.add((np.sin(phi)+.19*np.sin(2*phi))*expenv(t,.011,.113),
                         s,(.035+.044*grow)*(1. if r==0 else .67),0.,True)
            if (r==0 and k>=3) or (r==2 and k>=11):
                t=time(.41)
                kick=np.sin(2.*PI*(50.*t+.55*(1.-np.exp(-78.*t))))
                self.add(kick*expenv(t,.0018,.095),s,.100 if r==0 else .062,-.04,True)
            if k>=4 and j not in (31,59):
                t=time(.088)
                click=self.noise(t,2900,8800)*expenv(t,.004,.017)
                self.add(click,s+beat*.5,.0038+.006*grow,.19,True)
        # Slight air lift into the first run and release. No mid-song splice.
        for at in (self.cuts['run'], self.cuts['start']+22/30., self.cuts['finish']):
            t=time(.93)
            swell=self.noise(t,410,2440)*fade(t,.01,.75)*(1-fade(t,.76,.93))
            self.add(swell,at-.80,.011,.0,True)
        for s,key,level in ((27.,50,.086),(27.19,57,.045),(27.375,62,.071),
                            (27.75,69,.042),(28.125,74,.040)):
            self.ring(s,note(key),level,-.3 if key==62 else .18,.49,.014,True)
        # The last bell is timed to the crossing in the same recorded race.
        self.ring(self.finish, note(74), .043, -.15, .178, .006, True)
        self.ring(self.finish+.079, note(81), .018, .22, .13, .009, True)
        self.music *= 1.51
        t=np.arange(self.n)/SR
        # Briefly clear space for contact, then leave the final note to ring.
        for at,low,back in ((85./30.,.58,.52),(355./30.,.46,.56),
                            (393./30.,.29,1.1),(22.5,.18,.72)):
            dock=fade(t,at-.135,at+.03)*(1.-fade(t,at+.18,at+back))
            self.music*=(1.-(1-low)*dock[:,None])


if __name__=='__main__':
    plan=json.loads(Path('plans/bel-30.json').read_text())
    Passage(plan).mix('media/work/bel-30.wav')
