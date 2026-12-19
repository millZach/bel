"""Development screen for a standing skill behind the walker: checkpoints by obstacle size on fixed starts.

Usage: FL_TRACK=1 FL_LAND=1 python3 -B tests/station_screen.py trench runs/trench02/0200.npz runs/trench02/0300.npz --sizes 0 .5 1
The flip also needs --before NET --mid N. These starts are for choosing a checkpoint and never count as a result.
"""
import argparse
import numpy as np
from air import Skill, setups
from body import Batch, HULL, MASS, com
from learning import load
from station import MARGIN, course_range, tiles, practice, leap, dismount


def still(z, start, hz=30):
    """First decision from `start` on that begins a still second, per trial, or -1. The rule of the stop box at 30 Hz."""
    n, T = z.shape[:2]
    c = com(z)[:, :, :2]
    speed = np.linalg.norm((z[:, :, :, 7:9]*MASS[None, None, :, None]).sum(2)/MASS.sum(), axis=2)
    planted = (z[:, :, [4, 9], 13] > .5).all(2)
    out = np.full(n, -1)
    for i in range(n):
        for k in range(int(start[i]), T - hz):
            w = slice(k, k + hz + 1)
            if speed[i, w].mean() < .10 and np.linalg.norm(c[i, w] - c[i, k], axis=1).max() < .05 and planted[i, w].mean() > .9:
                out[i] = k
                break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['trench', 'box', 'flip'])
    p.add_argument('nets', nargs='+')
    p.add_argument('--before')
    p.add_argument('--mid', type=int, default=0)
    p.add_argument('--walker', default='runs/nav01/best.npz')
    p.add_argument('--sizes', type=float, nargs='+', default=[1.])
    p.add_argument('--n', type=int, default=48)
    p.add_argument('--seed', type=int, default=88123)
    p.add_argument('--lead', type=int, default=96)
    p.add_argument('--steps', type=int, default=120, help='decisions the skill has the body')
    p.add_argument('--scored', type=int, default=91, help='decisions the training score sees')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--course', action='store_true', help='floor grip, motor strength and body weight vary as widely as in the course starts')
    a = p.parse_args()
    assert HULL == 'arena' and (a.task == 'flip') == bool(a.before) == bool(a.mid)
    ground = 'box' if a.task == 'flip' else a.task
    rng = np.random.default_rng(a.seed)
    n = a.n
    c = setups(n, rng, 1.)
    if a.course:
        course_range(c, rng)
    ph = rng.uniform(0., 2*np.pi, n).astype('f')
    edge = (rng.uniform(.70, 1.10, n) + MARGIN[ground]).astype('f')
    walker = load(a.walker)
    before = Skill.read(a.before) if a.before else None
    k = a.lead + a.mid
    with Batch(n, a.threads, 224, 22) as b:
        for path in a.nets:
            skill, w = Skill.read(path)
            for size in a.sizes:
                rows = tiles(ground, edge, size)
                z, act = practice(b, walker, skill, w, c, ph, rows, edge - MARGIN[ground], a.lead, a.steps, before=before, mid=a.mid)
                s, u = z[:, k:k + a.scored + 1], act[:, k:k + a.scored + 1]
                r = dismount(s, u, edge, 1.) if a.task == 'flip' else leap(s, u, rows, a.task, edge, 1.)
                q = still(z[:, k:], r['land'])
                done = q[q >= 0]
                fell = (z[:, k:, [0, 1, 2, 3, 5, 6, 7, 8, 10, 11], 13].max(2) > .5).any(1)
                wait = 'still second begins %.2f s mean, %.2f s latest, %d never' % (done.mean()/30., done.max()/30., (q < 0).sum()) if len(done) else 'never still'
                print('%s size %.2f  pass %d of %d  and stayed up %d  feet %d stable %d fell %d (%d in %d decisions)  clear %.2f (%.2f to %.2f)  joint gap %.1f mm (worst %.1f)  land %.2f s  %s' % (
                    path, size, r['success'].sum(), n, (r['success'].astype(bool) & ~fell).sum(), r['feet'].sum(), r['stable'].sum(), r['body'].sum(), fell.sum(), a.steps,
                    r['clear'].mean(), r['clear'].min(), r['clear'].max(), 1000*r['gap'].mean(), 1000*r['gap'].max(), r['land'].mean()/30., wait), flush=True)


if __name__ == '__main__':
    main()
