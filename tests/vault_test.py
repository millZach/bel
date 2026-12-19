"""Stage 3 of the obstacle course on fresh four-point starts.

The flat run of stage 1, then the trench, the box and the backflip off it, in one trial.
Every request and motor command is rebuilt from the recorded states, then each trial is
replayed in a fresh world at 120 Hz. Stations are scored from the replayed states. No
repositioning. `--stand` is the development form: a standing start in front of the trench.
"""
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
import driveout, vault
from vault import NETS, PLAN, STAGES, LEAP, MOUNT, FLIP
from circuit import SPRINT, RUN
from circuit_test import soles, LINE, EDGE, PACE
from circuit_test import BOX as STOP
from station import TRENCH, BOX
from air import setups, backward, longest
from body import HULL, MASS, com, up, rest
from rollout import episode, write
from verify_batch import solve, power
from trackmeet import gate
from starts import opening
from terrain import Scan, sample

STATIONS = 'start sprint box line lane gap mount flip'.split()


def proof(b, nets, plan, flat):
    """Rebuild every request, network output, motor command and clock from the recorded states alone."""
    actors, skills = vault.crew(nets)
    hold = int(b['hold'][0])
    n = len(b['state'])
    p = vault.Plan(n, flat=flat, **plan)
    hands = vault.slots(skills, n)
    look = Scan(b['terrain'])
    assert (b['mode'][:, :hold + 1] == 5).all() and not b['mode'][:, hold + 1:].any()
    assert not b['impulse'].any() and (not flat or not b['config'][:, 7:13].any())
    assert (b['desired'][:, :hold + 1] == b['desired'][:, :1]).all() and (b['clock'][:, :hold + 1] == b['phase0'][:, None]).all()
    assert np.array_equal(b['terrain'], vault.lane(n, plan['trench'], plan['block']))
    for j in range(hold, b['state'].shape[1] - 1):
        q, ph, r = vault.decide(actors, hands, look, p, b['state'][:, j], b['desired'][:, j], b['clock'][:, j], j - hold)
        assert np.array_equal(q, b['desired'][:, j + 1]) and np.array_equal(ph, b['clock'][:, j + 1])
        for k, x in r.items():
            assert np.array_equal(x, b[k][:, j + 1]), k


def judge(f, z, side, plan, flat=True):
    hz = 120
    hold = int(f['hold'])
    k0 = 4*hold
    run = z[k0:]
    n = len(run)
    tick = np.arange(n)
    c = com(run)
    far = c[0, 1] - c[:, 1]
    vel = np.gradient(c[:, :2], axis=0)*hz
    speed = np.linalg.norm(vel, axis=1)
    forward = -vel[:, 1]
    smooth = np.convolve(forward, np.ones(30)/30., 'same')            # forward speed averaged over a quarter second
    stage = np.concatenate([f['stage'][hold + 1:hold + 2], np.repeat(f['stage'][hold + 1:], 4)])[:n]
    strength = power(z, f['config'])
    hands = run[:, [6, 11], 13].max(1) > .5
    other = run[:, [0, 1, 2, 3, 5, 7, 8, 10], 13].max(1) > .5
    boots = run[:, [4, 9], 13] > .5
    planted = boots.all(1)
    support = boots.any(1)
    air = ~(support | other | hands)
    skill = (stage == LEAP) | (stage == MOUNT) | (stage >= FLIP)
    # After the hands leave the track only the boots may touch. From two seconds on the body must stay up
    # while a flat network or the walker has it. A skill is held to the rules of its own station.
    start = flat & (tick <= 28)
    under = sample(f['terrain'][None], -run[None, :, [4, 9], 1].reshape(1, -1)).reshape(n, 2).max(1)     # the surface the boots are over
    low = (run[:, 0, 2] - under < .73) | (up(run[:, 1]) < .57)
    bad = other | (hands & ~start) | (~skill & ~(flat & (tick <= 240)) & low)
    d = -soles(run)                                                   # distance along the lane of both ends of both soles

    def first(mask):
        i = np.flatnonzero(mask)
        return int(i[0]) if len(i) else None
    fall = first(bad)

    def before(k):
        return k is not None and (fall is None or fall > k)

    def still(a):
        # Still for one second: the centre of mass within 5 cm, under 0.10 m/s on average, both boots down.
        w = slice(a, a + hz + 1)
        return a + hz < n and speed[w].mean() < .10 and np.linalg.norm(c[w, :2] - c[a, :2], axis=1).max() < .05 and planted[w].mean() > .9

    def settle(a, b, ok=lambda k: True):
        for k in range(a, max(a, b - hz), 4):
            if still(k) and ok(k):
                return k

    def window(mask):
        i = np.flatnonzero(mask)
        return (int(i[0]), int(i[-1]) + 1) if len(i) else None

    def flights(a, b):
        # Spans with nothing on the ground that begin inside the window. Each has a supported sample on either side.
        x = np.flatnonzero(np.diff(np.concatenate([[0], air.astype(int), [0]])))
        return [(int(i), int(j)) for i, j in zip(x[::2], x[1::2]) if a <= i < b and i > 0 and j < n]

    def at(x, k):
        return None if k is None else float(x[k])
    r = dict(clean=0)
    if flat:
        sole = c[0, 1] + d
        a = opening(z[:k0 + 181], hold, side)
        kb = first(stage != SPRINT)
        kr = first(stage >= RUN)
        kf = first(far >= LINE)
        early = (tick < (n if kb is None else kb)) & (far <= STOP[0])
        peak = float(smooth[early].max())
        sprint = bool(before(kb) and far[kb] <= STOP[0] and peak >= PACE)
        ka = settle(kb, n if kr is None else kr) if kb is not None else None
        inside = False
        took = None
        if ka is not None:
            w = slice(ka, ka + hz + 1)
            inside = bool(far[w].min() >= STOP[0] and far[w].max() <= STOP[1] and sole[w].min() >= STOP[0] and sole[w].max() <= STOP[1])
            slow = first(smooth[kb:] <= 1.)
            took = None if slow is None else slow/hz
        box = bool(ka is not None and inside and before(ka + hz))
        line = bool(before(kf))
        r.update(start=int(a['clean']), sprint=int(sprint), box=int(box), line=int(line))
    side_x = np.abs(run[:, 0, 0])
    kx = int(np.argmax(side_x))
    lane = bool(side_x[kx] <= EDGE)
    r.update(lane=int(lane))
    # Gap: one flight carries both boots from before the near edge to beyond the far edge. A still second follows.
    near, across = plan['trench'], plan['trench'] + TRENCH[0]
    gap = dict(gap=0, gap_toe_m=None, gap_clear_m=None, gap_air_s=None, gap_still_s=None, gap_land_s=None, gap_rest_s=None)
    w = window(stage == LEAP)
    for i, j in flights(*w) if w else []:
        if d[i - 1].max() <= near and d[j].min() >= across:
            k = settle(j, w[1])
            gap = dict(gap=int(before(None if k is None else k + hz)), gap_toe_m=float(near - d[i - 1].max()), gap_clear_m=float(d[j].min() - across),
                       gap_air_s=(j - i)/hz, gap_still_s=None if k is None else (k - w[0])/hz, gap_land_s=j/hz, gap_rest_s=None if k is None else k/hz)
            break
    r.update(gap)
    # Box: one flight from the ground ends with the boots on the top. A still second follows with both soles wholly on it.
    edge, end = plan['block'], plan['block'] + BOX[0]
    mount = dict(mount=0, mount_heel_m=None, mount_toe_m=None, mount_air_s=None, mount_still_s=None, mount_land_s=None, mount_rest_s=None)
    w = window(stage == MOUNT)
    for i, j in flights(*w) if w else []:
        top = run[j, [4, 9], 14:16].min(1) >= BOX[1] - .01
        if d[i - 1].max() <= edge and (top | ~boots[j]).all():
            k = settle(j, w[1], lambda k: d[k:k + hz + 1].min() >= edge and d[k:k + hz + 1].max() <= end)
            mount = dict(mount=int(before(None if k is None else k + hz)), mount_heel_m=float(d[j].min() - edge), mount_toe_m=float(end - d[j].max()),
                         mount_air_s=(j - i)/hz, mount_still_s=None if k is None else (k - w[0])/hz, mount_land_s=j/hz, mount_rest_s=None if k is None else k/hz)
            break
    r.update(mount)
    # Flip: the standing-flip rules from the top of the box, with both soles down beyond its far end and a still second after.
    flip = dict(flip=0, flip_air_s=None, flip_turn_deg=None, flip_landing_deg=None, flip_final_deg=None, flip_chest_up=None, flip_clear_m=None,
                flip_settled_s=None, flip_still_s=None, flip_gap_mm=None, flip_land_s=None, flip_rest_s=None, flip_travel_m=None, flip_toe_m=None)
    kv = first(stage >= FLIP)
    if kv is not None and n - kv > 8:
        seg = run[kv:]
        off, on, m = [int(x[0]) for x in longest((air[kv:] & np.maximum.accumulate(support[kv:]))[None, :])]
        lift = max(0, off - 1)
        turn = .4*np.degrees(np.unwrap(backward(seg[:, 0]))) + .6*np.degrees(np.unwrap(backward(seg[:, 1])))
        chest = up(seg[:, 1])
        pace = np.linalg.norm((seg[:, :, 7:10]*MASS[None, :, None]).sum(1)/MASS.sum(), axis=1)
        stand = (seg[:, 0, 2] > .90) & (chest > .88) & (up(seg[:, 0]) > .84) & support[kv:] & ~other[kv:] & (pace < .55)
        settled = (len(seg) - 1 - (np.flatnonzero(~stand)[-1] if (~stand).any() else 0))/hz
        joint = float(seg[:, :, 22].max()*1000.)
        rules = bool(support[kv + on] and not other[kv:].any() and not hands[kv:].any() and m >= 36 and settled >= .5 and joint < 21.
                     and turn[on] - turn[lift] > 267. and turn[on] > 312. and chest[lift:on + 1].min() < -.85 and 341. < turn[-1] - turn[0] < 379.)
        top = bool(((run[kv + lift, [4, 9], 14:16].min(1) >= BOX[1] - .01) | ~boots[kv + lift]).all())
        clear = float(d[kv + on].min() - end)
        k = settle(kv + on, n)
        flip = dict(flip=int(rules and top and clear >= 0. and before(None if k is None else k + hz)), flip_air_s=m/hz, flip_turn_deg=float(turn[on] - turn[lift]),
                    flip_landing_deg=float(turn[on]), flip_final_deg=float(turn[-1] - turn[0]), flip_chest_up=float(chest[lift:on + 1].min()), flip_clear_m=clear,
                    flip_settled_s=float(settled), flip_still_s=None if k is None else (k - kv)/hz, flip_gap_mm=joint,
                    flip_land_s=(kv + on)/hz, flip_rest_s=None if k is None else k/hz, flip_travel_m=float(c[kv, 1] - c[kv + on, 1]), flip_toe_m=float(end - d[kv].max()))
    r.update(flip)
    need = STATIONS if flat else STATIONS[4:]
    joint = float(z[:, :, 22].max()*1000)
    r['clean'] = int(all(r[k] for k in need) and fall is None and strength['worst_excess_Nm'] < .02 and joint < 21.)
    r.update(fell=int(fall is not None), fall_s=None if fall is None else fall/hz, fall_m=at(-c[:, 1], fall),
             fall_stage=None if fall is None else STAGES[stage[fall]], last_stage=STAGES[stage[-1]])
    if flat:
        r.update(peak_mps=peak, brake_at_m=at(far, kb), entry_mps=at(smooth, None if kb is None else max(0, kb - 15)),
                 slow_s=took, slow_mps2=None if not took else (float(smooth[max(0, kb - 15)]) - 1.)/took,
                 stop_at_m=at(far, ka), stop_s=None if ka is None else ka/hz, brake_m=None if ka is None else float(far[ka] - far[kb]),
                 line_s=None if kf is None else gate(far, LINE), release_ms=a['release_ms'], first_second_m=a['first_second_m'])
    r.update(end_m=float(-c[-1, 1]), side_m=float(side_x[kx]), side_at_m=float(-c[kx, 1]), seconds=(n - 1)/hz,
             joint_mm=joint, **strength)
    return r


def test(args):
    dest = Path('evaluation')/args.name
    dest.mkdir(parents=True, exist_ok=False)
    nets = {k: getattr(args, k) for k in NETS}
    plan = dict(PLAN)
    for item in args.set:
        k, v = item.split('=')
        assert k in PLAN, k
        plan[k] = float(v)
    n = args.n
    flat = not args.stand
    side = np.arange(n) % 2 if flat else np.zeros(n, int)
    if flat:
        c, q, ph = driveout.starts(n, args.seed, args.origin, args.spread, 1., side)
    else:
        # A standing start of the flip tests, the walking clock anywhere in its cycle.
        rng = np.random.default_rng(args.seed)
        c, q, ph = setups(n, rng, 1.), rest(n), rng.uniform(0., 2*np.pi, n).astype('f')
    hold = args.hold if flat else 0
    rows = []
    saved = set()
    decisions = 0
    for k in range(0, n, args.batch):
        sl = slice(k, min(n, k + args.batch))
        b, used = vault.run(c[sl], q[sl], ph[sl], nets, flat, hold, args.limit, args.iterations, args.corrections, args.threads, **plan)
        assert used == plan
        proof(b, nets, plan, flat)
        sol = solve(b, args.threads)
        decisions += b['state'].shape[0]*(b['state'].shape[1] - 1 - hold)
        for j, z in enumerate(sol):
            f = episode(b, j)
            r = judge(f, z, int(side[k + j]), plan, flat)
            rows.append(dict(index=k + j, side=int(side[k + j]), **r))
            for label, want in (('first', k + j == 0), ('pass', r['clean']), ('miss', not r['clean']), ('trial-%02d' % (k + j), k + j in args.keep)):
                if want and label not in saved:
                    saved.add(label)
                    write(dest/(label + '.npz'), b, j, index=k + j, side=side[k + j], plan=json.dumps(plan), nets=json.dumps(nets), flat=flat)
        print(k + len(sol), 'of', n, 'clean', sum(r['clean'] for r in rows), flush=True)
        del sol, b
    with (dest/'trials.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    names = ['clean', *(STATIONS if flat else STATIONS[4:]), 'fell']
    counts = {k: sum(r[k] for r in rows) for k in names}
    means = {}
    for k in rows[0]:
        x = [r[k] for r in rows if isinstance(r[k], (int, float)) and r[k] is not None]
        if k not in counts and k not in ('index', 'side') and x:
            means[k] = dict(mean=float(np.mean(x)), min=float(min(x)), max=float(max(x)), n=len(x))
    stages = {}
    for r in rows:
        if r['fall_stage']:
            stages[r['fall_stage']] = stages.get(r['fall_stage'], 0) + 1
    out = dict(name=args.name, n=n, seed=args.seed, start='blocks' if flat else 'stand', geometry=HULL, settings=[30, 120, args.iterations, args.corrections], hold=hold,
               origin=args.origin, spread=args.spread, plan=plan, nets=nets, counts=counts, falls_by_stage=stages, values=means,
               stop_box_m=STOP, line_m=LINE, lane_half_m=EDGE, sprint_mps=PACE, trench_m=TRENCH, box_m=BOX,
               sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in nets.items()},
               starts_sha256=hashlib.sha256(c.tobytes() + q.tobytes() + ph.tobytes()).hexdigest(),
               decisions_checked=int(decisions), commands_checked=int(decisions)*21, solver_steps_checked=int(decisions + n*hold)*4)
    (dest/'report.json').write_text(json.dumps(out, indent=2) + '\n')
    print(args.name, counts, stages)
    print(' '.join('%s %.2f' % (k, means[k]['mean']) for k in 'gap_toe_m gap_clear_m gap_still_s mount_heel_m mount_toe_m mount_still_s flip_toe_m flip_turn_deg flip_travel_m flip_clear_m flip_still_s seconds'.split() if k in means))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    for k, v in dict(n=12, seed=7311, batch=12, threads=6, iterations=224, corrections=22, hold=21, limit=100., origin=5.95, spread=.34).items():
        p.add_argument('--' + k, type=type(v), default=v)
    for k, v in NETS.items():
        p.add_argument('--' + k, default=v)
    p.add_argument('--stand', action='store_true', help='development: a standing start in front of the trench')
    p.add_argument('--set', nargs='*', default=[], help='plan settings such as trench=1.2')
    p.add_argument('--keep', nargs='*', type=int, default=[], help='trials to save whole, by index')
    test(p.parse_args())
