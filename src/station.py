"""Standing skills behind the walker: a jump across a trench, a jump onto a box and a backflip off it.

Each skill is the residual skill of air.py. A practice attempt begins with the frozen walking
network, which walks up to a mark and stops there. Then the skill has the body. Nothing resets,
moves or steadies the body in between, so the skill learns from the stands the walker really leaves.
"""
import numpy as np
from course import cadence, scan, command
from medley import guide

TOE, HEEL, ANKLE = .255, .0785, .1924      # ends of the sole in the boot frame, and its depth under the ankle


def soles(z):
    """Distance along the lane of the front and back end of each sole. Forward is -y."""
    q = z[..., [4, 9], 3:7]
    w, x, y, u = np.moveaxis(q, -1, 0)
    along = 1. - 2.*(x*x + u*u)             # how far the boot's own y axis points along the lane
    down = 2.*(y*u - w*x)                   # and its z axis
    d = -z[..., [4, 9], 1] + ANKLE*down
    return d + TOE*along, d - HEEL*along


class Mark:
    """Speed requests that bring the walker to a stop with its leading toes at a mark.

    The request shrinks with the measured distance left, so the last steps are short. It reads
    the boot poses only. `still` counts the decisions since the request reached zero.
    """
    def __init__(self, n, slow=.64, creep=.6, least=.3, lead=.03, fade=.5, rise=.66):
        self.slow, self.creep, self.least, self.lead, self.fade, self.rise = slow, creep, least, lead, fade, rise
        self.v = np.zeros(n, 'f')
        self.done = np.zeros(n, bool)
        self.still = np.zeros(n, 'i')

    def enter(self, rows, v=0.):
        """Start a new approach for these trials from the speed request they have now."""
        self.v = np.where(rows, v, self.v).astype('f')
        self.done &= ~rows
        self.still = np.where(rows, 0, self.still)

    def step(self, z, aim, active=None):
        left = aim - soles(z)[0].max(-1)
        on = np.ones(len(left), bool) if active is None else active
        self.done |= on & (left <= self.lead)
        go = np.minimum(np.clip(self.slow*left/self.creep, self.least, self.slow), self.v + self.slow/(30.*self.rise))
        v = np.where(self.done, np.maximum(0., self.v - self.slow/(30.*self.fade)), go).astype('f')
        self.v = np.where(on, v, self.v)
        self.still = np.where(on, np.where(self.v <= 0., self.still + 1, 0), self.still)
        return self.v


def walk(walker, z, q, ph, v, heights=None, gain=.18):
    """One decision of the walking network: the next motor request and clock."""
    h = guide(z, gain)
    o = scan(z, q, v, ph, h, heights=heights)[0]
    return command(q, walker.call(o)).astype('f'), (ph + np.float32(2*np.pi/30.)*cadence(v)).astype('f')


TRENCH = (.45, .30)       # length along the lane and depth
BOX = (.75, .25)          # length along the lane and height
MARGIN = dict(trench=.13, box=.20, edge=.07)   # where the walker aims its toes, short of the obstacle or of the far end of the box
OTHER = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11]


def tiles(task, edge, size=1.):
    """One obstacle per world, starting at `edge` metres. `size` scales its depth or height."""
    n = len(edge)
    r = np.zeros((n, 32, 4), 'f')
    r[:, :, :2] = 60.
    length, tall = TRENCH if task == 'trench' else BOX
    level = (-tall if task == 'trench' else tall)*size
    r[:, 0] = np.stack([np.full(n, -24.), edge, np.zeros(n), np.zeros(n)], 1)
    r[:, 1] = np.stack([edge, edge + length, np.full(n, level), np.full(n, level)], 1)
    r[:, 2] = np.stack([edge + length, np.full(n, 60.), np.zeros(n), np.zeros(n)], 1)
    return r


def practice(b, walker, skill, weights, c, ph, rows, aim, lead, h, detail=False, before=None, mid=0):
    """The walker stops at the mark for `lead` decisions, then the skill has the body for `h`.

    `before` is an optional frozen skill with its weights. It has the body for `mid` decisions
    between the walker and the learner, as the jump onto the box does before the flip.
    """
    from body import rest
    from terrain import Scan
    n = len(c)
    q = rest(n)
    wt = np.broadcast_to(np.asarray(weights, 'f').reshape(-1, skill.nc, 7), (n, skill.nc, 7))
    look = Scan(rows)
    b.terrain(rows)
    z = b.reset(c, q)
    total = lead + mid + h
    rec = np.empty((n, total + 1, 12, 24), 'f')
    act = np.zeros((n, total + 1, 21), 'f')
    rec[:, 0] = z
    act[:, 0] = q
    mark = Mark(n)
    ph = ph.astype('f').copy()
    for t in range(lead):
        # The walker stays on the level ground in front of the obstacle.
        q, ph = walk(walker, z, q, ph, mark.step(z, aim))
        z = b.advance(q)
        rec[:, t + 1] = z
        act[:, t + 1] = q
    if mid:
        first, w0 = before
        w0 = np.broadcast_to(np.asarray(w0, 'f').reshape(-1, first.nc, 7), (n, first.nc, 7))
        flight = first.start(n)
        for j in range(1, mid + 1):
            q, y, o = first.act(z, q, (j - 1)/30., w0, flight, ground=look(z)[:, :3])
            z = b.advance(q)
            rec[:, lead + j] = z
            act[:, lead + j] = q
    flight = skill.start(n)
    for j in range(1, h + 1):
        q, y, o = skill.act(z, q, (j - 1)/30., wt, flight, ground=look(z)[:, :3])
        z = b.advance(q)
        rec[:, lead + mid + j] = z
        act[:, lead + mid + j] = q
    if detail:
        return rec, act, mark
    return rec, act


def leap(z, act, rows, task, edge, phase=1.):
    """Score a jump from the samples after the hand-over. Heights are measured from the ground underneath."""
    from air import longest
    from body import MASS, up, com
    from terrain import sample
    from touchdown import measure
    n, T = z.shape[:2]
    row = np.arange(n)
    span = np.arange(T)[None, :]
    under = sample(rows, -z[:, :, [0, 4, 9], 1].reshape(n, -1)).reshape(n, T, 3)
    boot = z[:, :, [4, 9], 13] > .5
    other = z[:, :, OTHER, 13].max(2) > .5
    touch = other | boot.any(2)
    air = (~touch) & np.maximum.accumulate(boot.any(2), axis=1)
    first, landing, frames = longest(air)
    leave = np.maximum(first - 1, 0)
    toe, heel = soles(z)
    far = edge + TRENCH[0] if task == 'trench' else edge
    target = .22 if task == 'trench' else .5*(BOX[0] - TOE - HEEL)
    off = toe[row, leave].max(1)
    clear = heel[row, landing].min(1) - far        # how far past the edge the rear heel comes down
    body = com(z)
    hip = z[:, :, 0, 2] - under[:, :, 0]
    ch_up = up(z[:, :, 1])
    hip_up = up(z[:, :, 0])
    v = (z[:, :, :, 7:10]*MASS[None, None, :, None]).sum(2)/MASS.sum()
    vel = np.linalg.norm(v, axis=2)
    # Where the body's momentum would bring it to rest at touchdown. Boots thrown ahead of that point
    # reach far and cannot be stood on, so that part of the distance does not count.
    tall = np.maximum(.3, body[row, landing, 2] - under[row, landing, 1:].max(1))
    rest = -body[row, landing, 1] - v[row, landing, 1]*np.sqrt(tall/9.81)
    short = np.maximum(0., heel[row, landing].min(1) + .02 - rest)
    past = np.maximum(0., rest - toe[row, landing].max(1) + .02)
    reach = np.clip(clear - short, -.9, target) - 2.*np.maximum(0., clear - target - .08)
    spin = np.linalg.norm(z[:, :, 1, 10:13], axis=2)
    good = (ch_up > .89) & (hip_up > .83) & (hip > .89) & boot.any(2) & ~other & (vel < .54)
    stable = good[:, -15:].all(1)
    fell = other.any(1)
    landfeet = boot[row, landing].all(1) & ~other[row, landing] & (frames >= 3)
    torso = 1. - ch_up + .38*(1. - hip_up)
    low = np.maximum(0., 1.046 - hip)
    upright = np.exp(-3.*torso - 5.*low*low)
    quiet = upright*np.exp(-.65*vel**2 - .087*spin**2)
    finish = .60*upright[:, -13:].mean(1) + .55*quiet[:, -14:].mean(1) + .22*good[:, -13:].mean(1) + .26*stable
    survival = (np.cumsum(other, axis=1) == 0).mean(1)
    gap = z[:, :, :, 22].max((1, 2))
    effort = np.mean(np.diff(act, axis=1)**2, axis=(1, 2))
    side = np.abs(body[:, :, 0] - body[:, 0:1, 0]).max(1)
    airtime = frames/30.
    drive = np.clip(-v[row, first, 1], 0., 3.)     # forward speed of the body as it leaves the ground
    # Unbroken time on the boots with the chest up, from touchdown, as a share of what is left.
    standing = ~other & (ch_up > .5) & (hip > .40)
    after = span >= landing[:, None]
    held = (after & ~(np.cumsum(after & ~standing, 1) > 0)).sum(1)/np.maximum(1, after.sum(1))
    # Any earlier time off the ground is a hop before the jump.
    hops = (air & (span < first[:, None])).sum(1)
    level = z.copy()
    level[:, :, [4, 9], 14:16] -= under[:, :, 1:, None]
    m = measure(level, landing, 30)
    ready = np.clip((clear + .10)/.13, 0., 1.)*landfeet
    score = 7.*reach + 2.2*airtime + 1.2*np.minimum(drive, 2.4) - 2.*np.minimum(past, .5) + .66*landfeet + .45*upright[row, landing] + .48*survival + (1.15 + phase)*finish
    score += ready*(6.*held + 1.5*m['sole_quality'] + 1.2*m['planted_share'] + 1.5*m['soles_ok'] + 1.1*stable)
    score -= 47.*np.maximum(0., gap - .012) + .78*effort + .9*np.minimum(1., side) + .44*fell + .3*hops
    over = np.zeros(n)
    if task == 'box':
        # The toes must also come down short of the far end of the box.
        over = toe[row, landing].max(1) - (edge + BOX[0])
        score -= 6.*np.clip(over + .05, 0., .5)
    success = (clear >= .03) & landfeet & stable & ~fell & (gap < .02) & (frames >= 5)
    if task == 'box':
        success &= over <= -.03
    if task == 'trench':
        success &= off <= edge
    return dict(score=score, success=success, stable=stable, body=fell, feet=landfeet, planted=m['soles_ok'], launch=first, land=landing,
                flight=airtime, clear=clear, takeoff_toe=edge - off, travel=heel[row, landing].min(1) - heel[row, leave].min(1),
                rise=body[:, :, 2].max(1) - body[row, leave, 2], drive=drive, held=held, side=side, gap=gap, hops=hops, over=over,
                end_speed=vel[:, -1], short=short, past=past)


# Landing measures for the flip off the box. `ahead` is where the weight should be heading, in metres ahead of the boots.
# `spin` pays for a trunk that turns more slowly than 18 rad/s as the boots arrive, in full at 8 rad/s. A lesson may set its own values.
LANDING = dict(ahead=.13, width=.14, weight=5., spin=0.)


def course_range(c, rng):
    """Give practice starts the floor grip, motor strength and body weight ranges of the course's four-point starts (driveout.initial).

    Those starts vary all three about 1.4 times as widely as the starts of the flip tests, which the skills first practised on."""
    k = len(c)
    c[:, 0] = .91 + rng.uniform(-.14, .14, k)
    c[:, 1] = 1. + rng.uniform(-.06, .06, k)
    c[:, 13] = 1. + rng.uniform(-.05, .05, k)
    return c


def weak_end(c, rng, share):
    """Move a share of course-range practice starts to weak motors under a heavy body, where the flip off the box is lost most often.

    Strength over weight is then .90 to .98. The course range itself runs from .90 to 1.12."""
    k = len(c)
    m = rng.uniform(size=k) < share
    c[m, 1] = 1. + rng.uniform(-.06, -.02, k)[m]
    c[m, 13] = 1. + rng.uniform(0., .05, k)[m]
    return c


def dismount(z, act, edge, phase=1.):
    """Score a backflip off the far end of the box. The flip rewards of the flat floor apply, and the soles must clear the edge."""
    import stick
    from body import up
    r = stick.trial(z, act, 'flip', phase)
    n = len(z)
    row = np.arange(n)
    toe, heel = soles(z)
    land = r['land']
    clear = heel[row, land].min(1) - (edge + BOX[0])
    turned = np.clip((np.minimum(r['axis_turn'], r['rotation']) - 3.9)/1.1, 0., 1.)
    # Short of the edge every centimetre counts for more than any landing, so a flip that stays on the box is never the better one.
    # The slope runs on to 8 cm past the edge: this sample is up to a decision later than the first contact, and the body is still travelling.
    r['score'] = r['score'] + turned*(400.*(np.clip(clear, -.6, .08) + .6) + 9.*np.clip(clear - .08, 0., .12) + 2.*(clear >= .08)*r['feet'])
    # After the 25 cm drop the weight has to head further over the boots than on the flat floor. On development starts the landings
    # that stood were heading 13 cm ahead of the boots two samples after touchdown, and those that went over backwards 0 cm.
    # The flat-floor measure, which is best at 4 cm, is taken out and this one put in its place.
    lean = np.exp(-np.square((r['heading_m'] - LANDING['ahead'])/LANDING['width']))
    slow = np.clip((18. - np.abs(r['trunk_rate']))/10., 0., 1.)
    r['score'] = r['score'] + turned*r['feet']*(LANDING['weight']*lean - 2.5*r['over'] + LANDING['spin']*slow)
    r['success'] = r['success'] & (clear >= .06)
    r['planted'] = r['soles_ok'] & (clear >= .06) & r['stable'] & ~r['body']
    r.update(clear=clear, held=r['held_share'], travel=heel[row, land].min(1) - heel[:, 0].min(1), gap=r['gap'],
             start_toe=edge + BOX[0] - toe[:, 0].max(1))
    return r


def main():
    import argparse, csv, hashlib, json, time
    from air import Skill, setups
    from body import Batch, HULL, ROOT
    from learning import load
    from optimize import Evolution
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--task', choices=['trench', 'box', 'flip'], required=True)
    p.add_argument('--before', help='frozen jump onto the box, for the flip')
    p.add_argument('--mid', type=int, default=0, help='decisions the frozen jump has the body')
    p.add_argument('--base', default='runs/walk01/best.npz')
    p.add_argument('--walker', default='runs/nav01/best.npz')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, default=192)
    p.add_argument('--h', type=int, default=187, help='decisions per attempt: the approach and the skill together')
    p.add_argument('--lead', type=int, default=96, help='decisions the walker has to reach the mark and stand')
    p.add_argument('--updates', type=int, default=400)
    p.add_argument('--sigma', type=float, default=.3)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--iterations', type=int, default=224)
    p.add_argument('--corrections', type=int, default=22)
    p.add_argument('--init')
    p.add_argument('--level', type=float, default=0.)
    p.add_argument('--units', type=int, default=12)
    p.add_argument('--land', type=int, default=5)
    p.add_argument('--hold', type=float, default=.6)
    p.add_argument('--catch', type=int, default=1)
    p.add_argument('--repeat', type=int, default=4)
    p.add_argument('--stress', type=float, default=1.)
    p.add_argument('--course', action='store_true', help='floor grip, motor strength and body weight vary as widely as in the course starts')
    p.add_argument('--size', type=float, nargs=2, default=[0., 1.], help='obstacle depth or height at the start and end of the run')
    p.add_argument('--validate', type=int, default=20)
    a = p.parse_args()
    assert HULL == 'arena' and a.n % a.repeat == 0 and 0 <= a.lead and a.lead + a.mid < a.h
    assert (a.task == 'flip') == bool(a.before) == bool(a.mid) and (a.init or a.task != 'flip')
    n, h, task, skill_steps = a.n, a.h, a.task, a.h - a.lead - a.mid
    d = ROOT/'runs'/a.run
    d.mkdir(exist_ok=False)
    digest = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    (d/'config.json').write_text(json.dumps(dict(vars(a), geometry=HULL, walker_sha256=digest(a.walker),
                                               before_sha256=digest(a.before) if a.before else None), indent=2) + '\n')
    rng = np.random.default_rng(a.seed)
    space = np.random.default_rng(a.seed + 252)
    walker = load(a.walker)
    if a.init:
        net, center = Skill.read(a.init)
    else:
        net = Skill(a.base, a.units, land=a.land, hold=a.hold, catch=a.catch)
        center = np.zeros(net.ndim)
    es = Evolution(center.ravel(), n//a.repeat, rng, a.sigma)
    ground = 'box' if task == 'flip' else task
    margin = MARGIN[ground]
    before = Skill.read(a.before) if a.before else None

    def starts(k, rs, u):
        # Body and floor of the flip tests, the walking clock, and how far off the obstacle lies.
        c = setups(k, rs, u)
        if a.course:
            course_range(c, rs)
        return c, rs.uniform(0., 2*np.pi, k).astype('f'), (rs.uniform(.70, 1.10, k) + margin).astype('f')

    def attempt(b, y, c, ph, edge, size, level):
        rows = tiles(ground, edge, size)
        z, act = practice(b, walker, net, y, c, ph, rows, edge - margin, a.lead, skill_steps, before=before, mid=a.mid)
        k = a.lead + a.mid
        if task == 'flip':
            return z, dismount(z[:, k:], act[:, k:], edge, level)
        return z, leap(z[:, k:], act[:, k:], rows, task, edge, level)

    best = -1e6
    champion = -1e6
    candidate = es.m.copy()
    t0 = time.time()
    episodes = 0
    columns = []
    extra = dict(task=task, walker=a.walker, lead=a.lead, before=a.before or '', mid=a.mid)
    print('STATION', task, HULL, n, 'attempts per update', net.ndim, 'weights', net.base, flush=True)
    net.save(d/'0000.npz', center, update=0, steps=0, **extra, **es.pack())
    with Batch(n, a.threads, a.iterations, a.corrections) as b, Batch(34, min(a.threads, 4), a.iterations, a.corrections) as val, \
            (d/'history.csv').open('w', newline='', buffering=1) as fp, (d/'validation.csv').open('w', newline='', buffering=1) as vf:
        writer = csv.writer(fp)
        vr = csv.writer(vf)
        vr.writerow(['update', 'id', 'quality', 'mean_score', 'success', 'feet', 'stable', 'body', 'planted', 'mean_clear', 'min_clear', 'mean_flight', 'max_gap_mm'])
        for it in range(1, a.updates + 1):
            at = it/a.updates
            level = np.clip((at - .14)/.69, 0., 1.)
            u = np.clip(a.level + .016*level + .89*level**2.84, 0., 1.)*a.stress
            size = a.size[0] + (a.size[1] - a.size[0])*np.clip((at - .1)/.6, 0., 1.)
            y = es.candidates()
            y[-1] = es.m
            y[-2] = candidate
            # Every candidate meets the same starts, so their scores can be compared.
            c, ph, edge = (np.tile(x, (n//a.repeat,) + (1,)*(x.ndim - 1)) for x in starts(a.repeat, space, u))
            z, r = attempt(b, np.repeat(y, a.repeat, axis=0), c, ph, edge, size, level)
            vals = r['score'].reshape(-1, a.repeat)
            ranking = vals.mean(1) - .24*vals.std(1)
            es.learn(y, ranking)
            k = int(np.argmax(ranking))
            good = float(ranking[k])
            if good > champion:
                champion = good
                candidate = y[k].copy()
                net.save(d/'training-best.npz', candidate, update=it, steps=it*h*n, **extra, **es.pack())
            episodes += n
            seconds = time.time() - t0
            s = {name: round(float(np.mean(q.reshape(-1, a.repeat)[k])), 6) for name, q in r.items()}
            if not columns:
                columns = ['update', 'steps', 'seconds', 'episodes', 'difficulty', 'size', 'sigma', 'sps', 'quality', 'average', 'pass_rate', 'land_rate', 'stand_rate', 'best_slot', *s]
                writer.writerow(columns)
            writer.writerow([it, it*n*h, round(seconds, 2), episodes, u, size, es.sig, int(it*n*h/seconds), good, ranking.mean(),
                             r['success'].mean(), r['feet'].mean(), r['stable'].mean(), k*a.repeat, *s.values()])
            if it in (1, 3, 5) or it % 10 == 0:
                print(f"{it:04}  {it*n*h/seconds:.0f}/s  score {good:.2f}  mean {ranking.mean():.2f}  std {es.sig:.4f}  size {size:.2f}  clear {s['clear']:+.2f}  "
                      f"travel {s['travel']:.2f}  air {s['flight']:.2f}  held {s['held']:.2f}  pass {r['success'].sum()} / {n}", flush=True)
            if it % a.validate == 0 or it in (1, 5, 10, a.updates):
                V = np.stack([es.m, candidate])
                c, ph, edge = starts(17, np.random.default_rng(3664), .75)
                vz, m = attempt(val, np.repeat(V, 17, axis=0), np.tile(c, (2, 1)), np.tile(ph, 2), np.tile(edge, 2), 1., 1.)
                quality = []
                for j in range(2):
                    q = {name: x[j*17:(j + 1)*17] for name, x in m.items()}
                    value = float(q['score'].mean() + 5.1*q['success'].mean() + .32*q['stable'].mean() - .12*q['score'].std())
                    quality.append(value)
                    vr.writerow([it, j, round(value, 5), q['score'].mean(), q['success'].mean(), q['feet'].mean(), q['stable'].mean(), q['body'].mean(),
                                 q['planted'].mean(), q['clear'].mean(), q['clear'].min(), q['flight'].mean(), q['gap'].max()*1000])
                j = int(np.argmax(quality))
                net.save(d/f'{it:04d}.npz', V[j], update=it, steps=it*h*n, **extra, **es.pack())
                if quality[j] > best:
                    best = quality[j]
                    net.save(d/'best.npz', V[j], update=it, steps=it*h*n, **extra, **es.pack())
                print('TEST', it, 'score', round(quality[j], 2), 'success', int(m['success'][17*j:17*(j + 1)].sum()), 'of 17', 'best', round(best, 2), flush=True)
    print('FINISH', a.run, episodes, 'episodes', it*n*h, 'actions', round(time.time() - t0, 2), 's')


if __name__ == '__main__':
    main()
