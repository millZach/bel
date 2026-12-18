"""Build Bel's half-minute cut directly from the trial ledgers.

Every frame addresses its source simulation. The camera and glove mounts
are presentation data. A cut is allowed to skip time, never to change it.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from body import com
from choose_view import track, smooth, head_center
from coverage import safe

FALL = 'checks/shell-first/rise03-0240-15/000.npz'
RACE = 'evaluation/blocks-transfer-hundred/first.npz'
RUN = 'evaluation/sprint-verified/pace-195-first.npz'
STRIDE = 'evaluation/stride-check/pace-518-first.npz'
TRIAL = 'takes/train/walk-first.npz'
W, H = 960, 1080


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ease(t):
    v = np.clip(t, 0., 1.)
    return v*v*(3.-2.*v)


def plan():
    shots, cuts = [], []
    mount = json.loads(Path('plans/track-start.json').read_text())['hand_fit']
    with Path(RACE).with_name('trials.csv').open() as f:
        first = next(csv.DictReader(f))
    assert first['id'] == '0' and int(first['good']) == 1

    def cut(tag, title, sub, path, start, count, yaw, end, height=2.28, distance=5.8,
            elevation=5., lead=.09, roll=False, close=None):
        with np.load(path) as f:
            z = f['state']
            hold = int(f['hold']) if 'hold' in f else 0
        n = len(z)
        assert 0 <= start and start+count <= n
        idx = np.arange(start, start+count)
        follow = track(z, yaw=yaw, height=height, dist=distance, roll=roll,
                       kind=close or 'full', elev=elevation, ahead=lead, sigma=6)
        root = z[:,0,:3]
        center = smooth(.53*root+.27*head_center(z)+.1*z[:,4,:3]+.1*z[:,9,:3], 4.)
        position = com(z)
        travel = position[hold,1] - position[:,1]
        if hold:
            clearance = z[:, [6,11],2].min(1)
            free = ease((clearance-clearance[hold]-.009)/.38)
            free[:hold+1] = 0.
            free = np.maximum.accumulate(free)
        clip = []
        for j, k in enumerate(idx.tolist()):
            progress = ease(j / (count-1))
            cam = follow[k]
            angle = yaw + (end-yaw)*progress
            cam['yaw'] = float(angle)
            if close == 'boots':
                cam['focus'][2] = .46
            if tag in ('run','drive','start','finish'):
                target = center[k].copy()
                rise = ease((k-hold+6.5)/33.5) if hold else 1.
                target[1] -= lead*(.62+.38*rise)
                target[2] = .453+.494*rise
                cam.update(focus=target.tolist(),height=float(height-.94*(1.-rise)),
                           elevation=float(elevation+1.75*(1.-rise)))
            a = max(hold,k-30)
            v = float(30*(travel[k]-travel[a])/(k-a)) if k>a else 0.
            r = dict(source=path, index=k, tag=tag, camera=cam, long_course=True, pan=-.24,
                     speed_mps=v, distance_m=float(travel[k]), elapsed_s=(k-hold)/30.,
                     section=len(cuts), local=j, grip=.87, wrist=[11,-3,-9])
            if hold:
                ramp = float(free[k])
                r['grip'] = float(mount['grip']+(.87-mount['grip'])*ramp)
                r['wrist'] = {s: ((1-ramp)*np.array(mount['wrist'][s])+
                                   ramp*np.array([11,-3,-9])).tolist() for s in 'RL'}
            clip.append(r)
        if close is None:
            print(tag, 'projected margins', safe(clip,(.048,.079,.054,.071),W/H,5.),
                  'span', round(max(s['camera']['height'] for s in clip),2))
        cuts.append(dict(frame=len(shots),tag=tag,count=count,title=title,caption=sub,
                         source=path,first=start,sha256=sha(path)))
        shots.extend(clip)

    cut('trial','First attempt','Training replay',TRIAL,0,40,42,53,height=2.27)
    cut('fall','Losing balance','Untrained controller','takes/untrained.npz',41,73,51,72,
        height=2.30, roll=True, elevation=8.,lead=.02)
    cut('slide','Finding his feet','Walking  /  Update 80','takes/walk-0080.npz',22,45,60,76,
        height=1.16, distance=3.5,elevation=2.2,close='boots')
    cut('walk','First steps','Walking  /  Update 120','takes/walk-0120.npz',9,90,68,36)
    cut('shove','Keeping balance','Walking  /  Update 600','takes/push-walking.npz',28,90,28,49)
    cut('recover','Getting back up','Fall and recovery',FALL,38,180,55,72,
        height=2.35,elevation=8.5,lead=.01,roll=True)
    cut('run','First run','Running on both legs',RUN,126,90,68,45,height=2.34)
    cut('drive','Arm drive','Sprint training',STRIDE,181,67,29,57,height=2.32)
    cut('start','Track start','Four points of contact',RACE,0,135,53,75,
        height=2.32,elevation=4.2,distance=5.45,lead=.105)
    finish = round(30*float(first['time100_s'])) + 21
    cut('finish','100 metres','Same trial  /  Final stretch',RACE,finish-68,90,39,72,
        height=2.36,elevation=4.1,distance=5.94,lead=.126)
    assert len(shots) == 900 and cuts[-1]['frame'] == 810
    p = dict(title='Bel  /  From first steps to a sprint',fps=30,width=W,height=H,
             shots=shots,cuts=cuts,time100_s=float(first['time100_s']),speed_mph=float(first['mph']))
    Path('plans/bel-30.json').write_text(json.dumps(p,indent=1)+'\n')
    print('CUTS',[(c['tag'],c['frame']) for c in cuts])


if __name__ == '__main__':
    plan()
