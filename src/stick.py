"""Hold the landing of a flip.

Runs 35 and 36 learned to meet the floor with level soles after a full turn.
They still carried the spin of the flight and went over backwards. This adds
three measures to the landing reward of cushion.py: how long Bel stays on his
boots after touchdown, how slowly his trunk is turning as he arrives, and
whether his weight is heading over his boots rather than behind them. All
three are read from recorded poses. Nothing is imposed on the motion.
"""
import numpy as np
import aerial
import cushion
from body import MASS, up, com

OTHER = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11]


def hold(z, land):
    n, steps = z.shape[:2]
    i = np.arange(n)
    t = np.arange(steps)[None, :]
    standing = (z[:, :, OTHER, 13].max(2) < .5) & (up(z[:, :, 1]) > .5) & (z[:, :, 0, 2] > .40)
    after = t >= land[:, None]
    # Unbroken time off every other body part with the chest up, counted from
    # touchdown, as a share of what is left of the attempt.
    lost = np.cumsum(after & ~standing, 1) > 0
    held = (after & ~lost).sum(1) / np.maximum(1, after.sum(1))
    # Turning rate of the trunk on the last sample before touchdown.
    a = np.maximum(land - 1, 0)
    rate = .5 * (z[i, a, 0, 10] + z[i, a, 1, 10])
    calm = 1. / (1. + np.square(rate / 4.))
    # Where the weight is heading two samples after touchdown, measured ahead
    # of the boots. Forward is -y. 0.29 s is the fall time of a 0.8 m pendulum.
    b = np.minimum(land + 2, steps - 1)
    v = np.einsum('ijk,k->ij', z[:, :, :, 8], MASS) / MASS.sum()
    boots = .5 * (z[:, :, 4, 1] + z[:, :, 9, 1])
    heading = -(com(z)[i, b, 1] - boots[i, b]) - .29 * v[i, b]
    over = np.exp(-np.square((heading - .04) / .14))
    return dict(held_share=held, trunk_rate=rate, heading_m=heading, calm=calm, over=over)


def trial(z, act, task, phase=1.):
    assert task == 'flip'
    r = cushion.trial(z, act, task, phase)
    m = hold(z, r['land'])
    # Count the landing only after a whole turn that arrives on the boots.
    ready = np.clip((np.minimum(r['axis_turn'], r['rotation']) - 3.9) / 1.1, 0., 1.)
    r['score'] += ready * r['feet'] * (8. * m['held_share'] + 2.5 * m['calm'] + 2.5 * m['over'])
    r.update(m)
    return r


if __name__ == '__main__':
    aerial.evaluate = trial
    aerial.main()
