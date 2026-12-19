"""The backflip off the far end of the box, trained inside the course plan.

An attempt starts from a stand in front of the box. The frozen walker brings the body to the box,
the frozen jump puts it on top, the walker takes it to the far end, and the candidate flip has the
body from there. vault.Plan times every change for every trial, as it does in a course run.
Nothing resets or steadies the body in between.
"""
import numpy as np
import vault
from station import BOX, LANDING, MARGIN, OTHER, course_range, dismount, weak_end
from terrain import Scan


def attempt(b, actors, mount, flip, weights, c, ph, block, steps):
    """States, commands and the decision at which each trial's flip began, or -1 if the plan never got there."""
    from body import rest
    n = len(c)
    plan = vault.Plan(n, flat=False, first=vault.NEAR, trench=-10., block=block)
    hands = [None, vault.Slot(*mount, n), vault.Slot(flip, weights, n)]
    rows = vault.lane(n, -10., block)
    look = Scan(rows)
    b.terrain(rows)
    q = rest(n)
    z = b.reset(c, q)
    rec = np.empty((n, steps + 1, 12, 24), 'f')
    act = np.zeros((n, steps + 1, 21), 'f')
    rec[:, 0] = z
    act[:, 0] = q
    ph = ph.astype('f').copy()
    for t in range(steps):
        q, ph, _ = vault.decide(actors, hands, look, plan, z, q, ph, t)
        z = b.advance(q)
        rec[:, t + 1] = z
        act[:, t + 1] = q
    return rec, act, np.where(plan.stage >= vault.FLIP, plan.go, -1)


def score(rec, act, begun, block, h, phase=1.):
    """Score each flip from its own first decision. A trial with no clean stand on the box to flip from scores below every flip."""
    n, T = rec.shape[:2]
    ok = (begun >= 0) & (begun + h <= T - 1)
    g = np.where(ok, begun, 0)
    at = g[:, None] + np.arange(h + 1)[None, :]
    row = np.arange(n)[:, None]
    z, a = rec[row, at], act[row, at]
    early = np.arange(T)[None, :] <= g[:, None]
    clean = ~((rec[:, :, OTHER, 13].max(2) > .5) & early).any(1)
    top = (z[:, 0, [4, 9], 13] > .5).all(1) & (z[:, 0, [4, 9], 14:16].min((1, 2)) >= BOX[1] - .01)
    ok &= clean & top
    r = dismount(z, a, block, phase)
    r['score'] = np.where(ok, r['score'], -400.)
    r['success'] = r['success'] & ok
    r['valid'] = ok
    r['begun'] = begun
    return r


def main():
    import argparse, csv, hashlib, json, time
    import circuit
    from air import Skill, setups
    from body import Batch, HULL, ROOT
    from optimize import Evolution
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--mount', required=True, help='frozen jump onto the box')
    p.add_argument('--init', required=True, help='the flip to start from')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n', type=int, default=192)
    p.add_argument('--h', type=int, default=384, help='decisions per attempt, from the stand in front of the box')
    p.add_argument('--skill', type=int, default=91, help='decisions of the flip that are scored')
    p.add_argument('--updates', type=int, default=300)
    p.add_argument('--sigma', type=float, default=.12)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--iterations', type=int, default=224)
    p.add_argument('--corrections', type=int, default=22)
    p.add_argument('--repeat', type=int, default=4)
    p.add_argument('--validate', type=int, default=20)
    p.add_argument('--ahead', type=float, default=LANDING['ahead'], help='where the weight should be heading at the landing, metres ahead of the boots')
    p.add_argument('--width', type=float, default=LANDING['width'])
    p.add_argument('--spin', type=float, default=LANDING['spin'], help='reward for a trunk that turns slowly as the boots arrive')
    p.add_argument('--sight', action='store_true', help='add the three flight readings to the starting flip. Their weights start at zero')
    p.add_argument('--heft', action='store_true', help='add the body reading to the starting flip: the speed of the jump onto the box, with its own weights on the launch units. They start at zero')
    p.add_argument('--free', choices=['all', 'sight', 'heft'], default='all', help='the weights the search may change')
    p.add_argument('--stress', type=float, default=1., help='practice starts vary this many times as widely as the test starts')
    p.add_argument('--course', action='store_true', help='floor grip, motor strength and body weight vary as widely as in the course starts')
    p.add_argument('--weak', type=float, default=0., help='share of the practice starts moved to weak motors under a heavy body. Needs --course')
    a = p.parse_args()
    assert HULL == 'arena' and a.n % a.repeat == 0 and (a.course or not a.weak)
    LANDING.update(ahead=a.ahead, width=a.width, spin=a.spin)
    n, h = a.n, a.h
    d = ROOT/'runs'/a.run
    d.mkdir(exist_ok=False)
    digest = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    nets = {k: v for k, v in circuit.NETS.items()}
    (d/'config.json').write_text(json.dumps(dict(vars(a), geometry=HULL, plan={k: vault.PLAN[k] for k in ('wait', 'mount', 'flip')}, margin=MARGIN, box=BOX, landing=LANDING,
                                               nets=nets, sha256={k: digest(v) for k, v in dict(nets, mount=a.mount, init=a.init).items()}), indent=2) + '\n')
    rng = np.random.default_rng(a.seed)
    space = np.random.default_rng(a.seed + 252)
    actors = circuit.crew()
    mount = Skill.read(a.mount)
    net, center = Skill.read(a.init)
    if a.sight:
        net, center = net.extend(center, sight=1)
    if a.heft:
        net, center = net.extend(center, heft=1)
    center = np.asarray(center, 'd').ravel()
    # The search may be held to the weights of the flight readings. Every other weight then stays as the starting flip has it.
    open_ = np.ones(net.ndim, bool)
    if a.free == 'sight':
        assert net.sight and not net.heft
        open_[:-7*net.sight] = False
    if a.free == 'heft':
        assert net.heft
        open_[:-7*net.heft] = False

    def whole(y):
        full = np.tile(center, (len(y), 1))
        full[:, open_] = y
        return full
    es = Evolution(center[open_], n//a.repeat, rng, a.sigma)

    def starts(k, rs):
        # Body and floor of the flip tests, the walking clock, and how far off the box stands.
        c = setups(k, rs, a.stress)
        if a.course:
            course_range(c, rs)
        if a.weak:
            weak_end(c, rs, a.weak)
        return c, rs.uniform(0., 2*np.pi, k).astype('f'), (rs.uniform(.45, .75, k) + MARGIN['box']).astype('f')

    def run(b, y, c, ph, block):
        rec, act, begun = attempt(b, actors, mount, net, y, c, ph, block, h)
        return score(rec, act, begun, block, a.skill)

    def pick(b, k, rs, y):
        # Keep starts on which the frozen part of the plan delivers a stand at the far end. The flip cannot mend the others.
        out = []
        tried = 0
        while sum(len(x[0]) for x in out) < k and tried < 6:
            c, ph, block = starts(b.n, rs)
            good = run(b, np.tile(y, (b.n, 1)), c, ph, block)['valid']
            out.append((c[good], ph[good], block[good]))
            tried += 1
        c, ph, block = (np.concatenate(x)[:k] for x in zip(*out))
        assert len(c) == k, 'the plan delivered too few stands on the box'
        return c, ph, block, tried

    best = -1e6
    champion = -1e6
    candidate = whole(es.m[None])[0]
    t0 = time.time()
    episodes = 0
    columns = []
    extra = dict(task='flip', mount=a.mount, walker=circuit.NETS['walk'])
    print('DISMOUNT', HULL, n, 'attempts per update', net.ndim, 'weights', net.base, flush=True)
    net.save(d/'0000.npz', center, update=0, steps=0, **extra, **es.pack())
    with Batch(n, a.threads, a.iterations, a.corrections) as b, Batch(12, min(a.threads, 4), a.iterations, a.corrections) as pre, \
            Batch(34, min(a.threads, 4), a.iterations, a.corrections) as val, \
            (d/'history.csv').open('w', newline='', buffering=1) as fp, (d/'validation.csv').open('w', newline='', buffering=1) as vf:
        writer = csv.writer(fp)
        vr = csv.writer(vf)
        vr.writerow(['update', 'id', 'quality', 'mean_score', 'success', 'valid', 'feet', 'stable', 'body', 'planted', 'mean_clear', 'min_clear', 'max_gap_mm'])
        vc, vph, vblock, _ = pick(pre, 17, np.random.default_rng(3664), center)
        for it in range(1, a.updates + 1):
            x = es.candidates()
            x[-1] = es.m
            x[-2] = candidate[open_]
            y = whole(x)
            # Every candidate meets the same starts, so their scores can be compared.
            c, ph, block, tried = pick(pre, a.repeat, space, y[-1])
            c, ph, block = (np.tile(x, (n//a.repeat,) + (1,)*(x.ndim - 1)) for x in (c, ph, block))
            r = run(b, np.repeat(y, a.repeat, axis=0), c, ph, block)
            vals = r['score'].reshape(-1, a.repeat)
            ranking = vals.mean(1) - .24*vals.std(1)
            es.learn(x, ranking)
            k = int(np.argmax(ranking))
            good = float(ranking[k])
            if good > champion:
                champion = good
                candidate = y[k].copy()
                net.save(d/'training-best.npz', candidate, update=it, steps=it*h*n, **extra, **es.pack())
            episodes += n
            seconds = time.time() - t0
            s = {name: round(float(np.mean(q.reshape(-1, a.repeat)[k])), 6) for name, q in r.items() if np.ndim(q) == 1}
            if not columns:
                columns = ['update', 'steps', 'seconds', 'episodes', 'sigma', 'sps', 'quality', 'average', 'pass_rate', 'valid_rate', 'draws', 'best_slot', *s]
                writer.writerow(columns)
            writer.writerow([it, it*n*h, round(seconds, 2), episodes, es.sig, int(it*n*h/seconds), good, ranking.mean(),
                             r['success'].mean(), r['valid'].mean(), tried, k*a.repeat, *s.values()])
            if it in (1, 3, 5) or it % 10 == 0:
                print(f"{it:04}  {it*n*h/seconds:.0f}/s  score {good:.2f}  mean {ranking.mean():.2f}  std {es.sig:.4f}  clear {s['clear']:+.2f}  travel {s['travel']:.2f}  "
                      f"turn {s['rotation']:.2f}  held {s['held']:.2f}  valid {r['valid'].mean():.2f}  pass {r['success'].sum()} / {n}", flush=True)
            if it % a.validate == 0 or it in (1, 5, 10, a.updates):
                V = np.stack([whole(es.m[None])[0], candidate])
                m = run(val, np.repeat(V, 17, axis=0), np.tile(vc, (2, 1)), np.tile(vph, 2), np.tile(vblock, 2))
                quality = []
                for j in range(2):
                    q = {name: x[j*17:(j + 1)*17] for name, x in m.items()}
                    value = float(q['score'].mean() + 5.1*q['success'].mean() + .32*q['stable'].mean() - .12*q['score'].std())
                    quality.append(value)
                    vr.writerow([it, j, round(value, 5), q['score'].mean(), q['success'].mean(), q['valid'].mean(), q['feet'].mean(), q['stable'].mean(), q['body'].mean(),
                                 q['planted'].mean(), q['clear'].mean(), q['clear'].min(), q['gap'].max()*1000])
                j = int(np.argmax(quality))
                net.save(d/f'{it:04d}.npz', V[j], update=it, steps=it*h*n, **extra, **es.pack())
                if quality[j] > best:
                    best = quality[j]
                    net.save(d/'best.npz', V[j], update=it, steps=it*h*n, **extra, **es.pack())
                print('TEST', it, 'score', round(quality[j], 2), 'success', int(m['success'][17*j:17*(j + 1)].sum()), 'of 17', 'best', round(best, 2), flush=True)
    print('FINISH', a.run, episodes, 'episodes', it*n*h, 'actions', round(time.time() - t0, 2), 's')


if __name__ == '__main__':
    main()
