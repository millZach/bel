"""Targeted checks for the arena build: terrain tiles with the landing contact.

Usage:
    FL_TRACK=1 FL_LAND=1 python3 -B tests/arena_check.py [recorded landing-build take.npz ...]
With no course assigned the arena build must repeat a landing-build recording bit for bit.
On a course a body part reports support only within 2.5 mm of the ground that is under it.
"""
import sys
from body import *

TOE, HEEL, BOUND = .255, .0785, .0025


def tiles(rows, n):
    r = np.zeros((n, 32, 4), 'f')
    r[:, :len(rows)] = np.asarray(rows, 'f')
    return r


def hold(rows, height=0., seconds=1.5, n=1):
    """Stand in the rest pose with no controller. Returns the 120 Hz states."""
    c = config(n)
    c[:, 6] = height
    q = rest(n)
    with Batch(n, threads=1, iterations=32, corrections=7) as b:
        if rows is not None:
            b.terrain(tiles(rows, n))
        z = [b.reset(c, q).copy()]
        for _ in range(round(seconds*120)):
            z.append(b.advance(q, ticks=1).copy())
    return np.stack(z, 1)[0]


def replay(path):
    with np.load(path) as f:
        assert str(f['geometry']) == 'landing', path
        fps, hz, it, co = map(int, f['settings'])
        z = f['state']
        with Batch(1, threads=1, iterations=it, corrections=co, hz=hz) as b:
            b.reset(f['config'][:1], f['initial'][:1])
            for t in range(len(z)):
                solved = b.advance(f['desired'][t:t+1], f['impulse'][t:t+1], ticks=hz//fps)
                assert np.array_equal(z[t], solved[0]), (path, t)
    print('MATCH', path, len(z), 'decisions on the arena build with no course')


def main():
    assert HULL == 'arena'
    for path in sys.argv[1:]:
        replay(path)
    flat = [[-20., 30., 0., 0.], [30., 60., 0., 0.]]
    a = hold(flat)
    pelvis = float(a[0, 0, 2])
    boots = a[:, [4, 9]]
    assert (boots[60:, :, 13] == 1).all() and a[:, 0, 2].min() > .9
    toe = float(-boots[0, :, 1].mean()) + TOE        # distance of the toes ahead of the origin
    heel = toe - TOE - HEEL

    # Level ground 25 cm up. The same stand, with the support flags of the flat course.
    high = hold([[-20., 30., .25, .25], [30., 60., .25, .25]], height=pelvis+.25)
    assert (high[60:, [4, 9], 13] == 1).all()
    assert np.abs(high[:, :, 2] - a[:, :, 2] - .25).max() < 2e-3 and np.abs(high[:, :, :2] - a[:, :, :2]).max() < 2e-3
    assert (high[60:, [4, 9], 13] == a[60:, [4, 9], 13]).all()
    print('raised ground: boots supported, largest difference from the flat course %.2f mm'
          % (1e3*max(np.abs(high[:, :, 2] - a[:, :, 2] - .25).max(), np.abs(high[:, :, :2] - a[:, :, :2]).max())))

    # A drop of 5 cm onto the raised ground. No support is reported until the boots are within the bound.
    drop = hold([[-20., 30., .25, .25], [30., 60., .25, .25]], height=pelvis+.30, seconds=.6)
    gap = drop[:, [4, 9], 23] - .25
    flag = drop[:, [4, 9], 13] > .5
    assert flag.any(0).all() and not flag[gap > BOUND+1e-5].any()
    first = int(np.flatnonzero(flag.any(1))[0])
    assert first > 5 and gap[first-1].min() < .046
    print('drop: first support at sample %d with the soles %.2f mm up, none in %d earlier samples inside the 46 mm contact margin'
          % (first, 1e3*gap[first].min(), int((gap[:first].min(1) < .046).sum())))

    # Both boots over a 30 cm trench. They fall to its floor before any support is reported.
    trench = hold([[-20., heel-.10, 0., 0.], [heel-.10, toe+.10, -.30, -.30], [toe+.10, 30., 0., 0.]], seconds=.6)
    flag = trench[:, [4, 9], 13] > .5
    first = int(np.flatnonzero(flag.any(1))[0])
    low = trench[first, [4, 9], 23][flag[first]]
    assert (low <= -.30+BOUND+1e-5).all() and first > 20
    print('trench: first boot support at sample %d, lowest point %.1f mm' % (first, 1e3*low.min()))

    # Heels on the rim and the front 12 cm of both soles over the trench. The edge carries the boots.
    edge = hold([[-20., toe-.12, 0., 0.], [toe-.12, toe+.60, -.30, -.30], [toe+.60, 30., 0., 0.]], seconds=1.)
    flag = edge[:, [4, 9], 13] > .5
    assert flag[30:].mean() > .9 and edge[:, 0, 2].min() > .9
    print('edge: boots supported in %.1f%% of samples from 0.25 s, pelvis stays above %.3f m' % (100*flag[30:].mean(), edge[:, 0, 2].min()))

    # The same edge after a 5 cm drop. Nothing is reported while the soles are above the bound.
    edge = hold([[-20., toe-.12, 0., 0.], [toe-.12, toe+.60, -.30, -.30], [toe+.60, 30., 0., 0.]], height=pelvis+.05, seconds=.5)
    flag = edge[:, [4, 9], 13] > .5
    gap = edge[:, [4, 9], 23]
    first = int(np.flatnonzero(flag.any(1))[0])
    assert not flag[gap > .006].any() and first > 5
    print('edge drop: first support at sample %d with the lowest point %.2f mm up' % (first, 1e3*gap[first].min()))

    # Toes 3 cm short of a 25 cm box. The ground carries the boots and the box face does not count as the floor under them.
    box = hold([[-20., toe+.03, 0., 0.], [toe+.03, toe+.83, .25, .25], [toe+.83, 30., 0., 0.]], seconds=1.)
    assert (box[60:, [4, 9], 13] == 1).all() and np.abs(box[:, :, :3] - a[:121, :, :3]).max() < 2e-3
    print('box ahead: boots supported, largest difference from the flat course %.2f mm' % (1e3*np.abs(box[:, :, :3] - a[:121, :, :3]).max()))
    print('ARENA CHECKS PASSED')


if __name__ == '__main__':
    main()
