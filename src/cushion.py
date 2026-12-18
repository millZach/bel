"""Fine tune the learned airborne skill for a supported landing."""
import aerial
import standing
from touchdown import measure, landing_bonus


def trial(z, act, task, phase=1.):
    r = standing.trial(z, act, task, phase)
    m = measure(z, r['land'], 30)
    r['score'] += landing_bonus(r, m, task, phase)
    r['success'] &= m['soles_ok']
    r.update(m)
    return r


if __name__ == '__main__':
    aerial.evaluate = trial
    aerial.main()
