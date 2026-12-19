"""Known limit of the course tiles: a part that arrives fast can pass through one.

Drops the standing body, level and pitched 0.35 rad either way, onto the plain floor and onto a
course tile at 3 to 13 m/s, with and without 8 m/s of forward speed. Start heights a centimetre
apart put the first overlap anywhere within a 120 Hz step. A drop counts as through when any part
ends more than 30 cm below the surface. The flip off the box brings the boots round at about
9 m/s down and 8 m/s forward, so the course judge fails any trial with 21 mm of joint separation.
Needs the arena build. Prints the counts and changes nothing.
"""
import numpy as np
import vault
from body import Batch, config, rest, HULL


def drops(forward, tile, threads=4, iterations=224, corrections=22):
    speeds = np.arange(3., 13.5, 1.)
    S, T, D = np.meshgrid(speeds, (-.35, 0., .35), np.arange(0., .08, .01), indexing='ij')
    n = S.size
    c = config(n, friction=.95, height=-(.30 + D.ravel()), vz=-S.ravel(), vy=-forward, pitch=T.ravel())
    with Batch(n, threads, iterations, corrections) as b:
        if tile:
            b.terrain(vault.lane(n, -3.0, -1.15))      # the box ends 0.40 m behind the body, as it does behind a flip landing
        q = rest(n)
        z = b.reset(c, q)
        low = z[:, :, 23].min(1)
        gap = z[:, :, 22].max(1)
        for _ in range(40):
            z = b.advance(q, ticks=1)
            low = np.minimum(low, z[:, :, 23].min(1))
            gap = np.maximum(gap, z[:, :, 22].max(1))
    return speeds, (low < -.30).reshape(S.shape), low.reshape(S.shape), gap.reshape(S.shape)


if __name__ == '__main__':
    assert HULL == 'arena'
    for forward in (0., 8.):
        for tile in (False, True):
            speeds, through, low, gap = drops(forward, tile)
            print('%s, %g m/s forward: %d of %d drops went through' % ('course tile' if tile else 'plain floor', forward, through.sum(), through.size))
            for i in np.flatnonzero(through.any((1, 2))):
                print('  %4.1f m/s down: %d of %d, lowest %.2f m, widest joint gap %.0f mm' % (speeds[i], through[i].sum(), through[i].size, low[i].min(), 1000*gap[i].max()))
