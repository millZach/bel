"""Development screen for the flip off the box: checkpoints on fixed stands in front of the box, inside the course plan.

Usage: FL_TRACK=1 FL_LAND=1 python3 -B tests/dismount_screen.py runs/dismount12/0040.npz --mount runs/box03/0130.npz --course
The frozen walker and the frozen box jump deliver each stand, as in training. A flip stands when the trainer calls its
landing stable and nothing but the boots touched. A start on which the frozen part fails never reaches the flip and is
left out of the count. These starts are for choosing a checkpoint and never count as a result.
"""
import argparse
import numpy as np
import circuit, dismount, vault
from air import Skill, setups
from body import Batch, HULL
from station import MARGIN, course_range


def main():
    p = argparse.ArgumentParser()
    p.add_argument('nets', nargs='+')
    p.add_argument('--mount', default=vault.NETS['mount'], help='the frozen box jump in front of the flip')
    p.add_argument('--n', type=int, default=96)
    p.add_argument('--seed', type=int, default=9921)
    p.add_argument('--steps', type=int, default=382, help='decisions per attempt, as in training')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--course', action='store_true', help='floor grip, motor strength and body weight vary as widely as in the course starts')
    a = p.parse_args()
    assert HULL == 'arena'
    rng = np.random.default_rng(a.seed)
    n = a.n
    c = setups(n, rng, 1.)
    if a.course:
        course_range(c, rng)
    ph = rng.uniform(0., 2*np.pi, n).astype('f')
    block = (rng.uniform(.45, .75, n) + MARGIN['box']).astype('f')
    actors = circuit.crew()
    mount = Skill.read(a.mount)
    with Batch(n, a.threads, 224, 22) as b:
        for path in a.nets:
            flip, w = Skill.read(path)
            rec, act, begun = dismount.attempt(b, actors, mount, flip, np.tile(np.asarray(w, 'd').ravel(), (n, 1)), c, ph, block, a.steps)
            r = dismount.score(rec, act, begun, block, 91)
            ok = r['valid']
            stood = ok & r['stable'].astype(bool) & ~r['body'].astype(bool)
            print('%s  stood %d of %d that reached the flip, %d fell, of %d starts' % (path, stood.sum(), ok.sum(), (ok & ~stood).sum(), n), flush=True)


if __name__ == '__main__':
    main()
