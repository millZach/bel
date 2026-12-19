"""Fingerprint the selected physics build with a fixed open-loop motion.

Usage, with the build flags of the library under test:
    python3 -B tests/build_check.py [flat|steps]
Two worlds squat and sway for three seconds with no controller and a third falls on its front. The digest covers every 120 Hz state.
Run it before and after a native change. An unchanged build must print the same digest.
`flat` and `steps` lay a tiled course under the body and need a build with terrain.
"""
import hashlib
import sys
from body import *


def course(kind):
    r = np.zeros((1, 32, 4), 'f')
    if kind == 'flat':
        r[0, 0] = [-20., 30., 0., 0.]
        r[0, 1] = [30., 60., 0., 0.]
    elif kind == 'steps':
        # Level ground, a 30 cm deep trench 45 cm long that starts 30 cm ahead, then a 25 cm box.
        r[0, :5] = [[-20., .30, 0., 0.], [.30, .75, -.30, -.30], [.75, 1.6, 0., 0.], [1.6, 2.4, .25, .25], [2.4, 30., 0., 0.]]
    else:
        raise ValueError(kind)
    return r


def motion(kind=None, seconds=3., iterations=32, corrections=7, height=0., ahead=0.):
    n = 3
    c = config(n)
    c[1, 3:6] = [.02, -.015, .03]
    c[2, 3] = -.55
    c[:, 6] = height
    q = rest(n)
    out = []
    with Batch(n, threads=1, iterations=iterations, corrections=corrections) as b:
        if kind is not None:
            ground = np.repeat(course(kind), n, 0)
            ground[:, :, :2] -= ahead
            b.terrain(ground)
        out.append(b.reset(c, q).copy())
        for t in range(round(seconds*120)):
            s = np.sin(2*np.pi*t/120.*np.array([.7, 1.1, .9], 'f'))[:, None]
            target = q.copy()
            target[:, [6, 15]] += .5*s          # knees
            target[:, [3, 12]] -= .25*s         # hip pitch
            target[:, [7, 16]] -= .25*s         # ankle pitch
            target[:, [0]] += .2*s              # spine pitch
            target[:, [9, 18]] -= .6*np.abs(s)  # shoulders
            out.append(b.advance(target.astype('f'), ticks=1).copy())
    return np.stack(out, 1)


if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else None
    z = motion(kind)
    assert np.isfinite(z).all()
    boots = z[:, :, [4, 9], 13].mean()
    other = z[:, :, [0, 1, 2, 3, 5, 6, 7, 8, 10, 11], 13].max(2).mean()
    print(HULL, kind or 'floor', hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest(),
          'boot contact %.3f' % boots, 'other contact %.3f' % other, 'lowest pelvis %.3f' % z[:, :, 0, 2].min())
