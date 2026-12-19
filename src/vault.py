"""Stage 3 of the obstacle course: clear the trench, jump onto the box, walk to its far end and backflip off it.

The flat run of circuit.py comes first and is unchanged up to the line. There Bel walks on
instead of turning. The walking network stops at a mark in front of each obstacle and a
standing skill takes the body. Every change is triggered by measured poses or by the time
since the last change, one trial at a time. No reset, push or dynamic-body override between
controllers.
"""
from pathlib import Path
import numpy as np
import circuit, driveout, relay, velocity
from circuit import SPRINT, BRAKE, HALT, WALK, RUN, EASE
from course import Batch, HULL, cadence, scan, command
from medley import guide
from air import Skill
from body import MASS
from station import Mark, MARGIN, TRENCH, BOX
from terrain import Scan

REACH, LEAP, NEAR, MOUNT, EDGE, FLIP, DONE = range(6, 13)
STAGES = 'sprint brake halt walk run ease reach leap near mount edge flip done'.split()
NETS = dict(circuit.NETS, trench='runs/trench03/0150.npz', mount='runs/box04/0140.npz', flip='runs/dismount14/0015.npz')
PLAN = dict(circuit.PLAN, line=47.,               # where the flat plan hands over. The 48 m line is judged from the recorded states
            trench=50., block=52.,                # where the trench and the box begin, in metres ahead of the starting position
            wait=1.2,                             # stand this long at a mark before the skill starts: the middle of the stands in training
            leap=4., mount=4., flip=4.)           # how long each skill has the body: a landing and a still second fit


def lane(n, trench, block):
    """The flat lane with the trench and the box. One row per slab: start, end and the height at both ends."""
    r = np.zeros((n, 32, 4), 'f')
    r[:, :, :2] = 60.
    one = np.ones(n)
    a, b = trench*one, block*one                # one distance for every trial, or one per trial
    r[:, :5] = np.stack([np.stack(x, 1) for x in ([-24.*one, a, 0.*one, 0.*one], [a, a + TRENCH[0], -TRENCH[1]*one, -TRENCH[1]*one],
                                                  [a + TRENCH[0], b, 0.*one, 0.*one], [b, b + BOX[0], BOX[1]*one, BOX[1]*one],
                                                  [b + BOX[0], 60.*one, 0.*one, 0.*one])], 1)
    return r


class Plan:
    """Requests and the controller in charge for every trial, from the measured state alone."""
    def __init__(self, n, flat=True, first=REACH, **kw):
        unknown = set(kw) - set(PLAN)
        assert not unknown, unknown
        self.p = dict(PLAN, **kw)
        self.n = n
        self.flat = circuit.Plan(n, **{k: v for k, v in self.p.items() if k in circuit.PLAN}) if flat else None
        self.stage = np.zeros(n, 'i') if flat else np.full(n, first, 'i')     # without the flat run a trial begins in front of an obstacle
        self.mark = np.zeros(n, 'i')
        self.go = np.zeros(n, 'i')              # the decision at which the skill in charge began
        self.mixed = np.zeros(n, bool)          # still handing over from the fast network at the line
        self.to = Mark(n)
        self.gate = np.zeros(n, 'f')
        self.mean = np.zeros(n, 'f')

    def step(self, z, t):
        p = self.p
        n = self.n
        v = np.zeros(n, 'f')
        beta = np.zeros(n, 'f')
        lane_heading = guide(z, p['gain'])
        h = lane_heading
        if self.flat is not None:
            v, h, beta, s = self.flat.step(z, t)
            self.gate, self.mean = self.flat.gate.copy(), self.flat.mean.copy()
            # At the line the flat plan would turn about. Walk on to the trench instead.
            arrive = (self.stage < REACH) & (s >= circuit.TURN)
            self.stage = np.where(self.stage < REACH, np.where(arrive, REACH, s), self.stage).astype('i')
            self.to.enter(arrive, v)
            self.mark[arrive] = t
            self.mixed |= arrive
        s = self.stage
        own = s >= REACH
        age = t - self.mark
        walking = (s == REACH) | (s == NEAR) | (s == EDGE)
        aim = np.select([s == REACH, s == NEAR], [p['trench'] - MARGIN['trench'], p['block'] - MARGIN['box']],
                        p['block'] + BOX[0] - MARGIN['edge']).astype('f')
        request = self.to.step(z, aim, active=walking)
        ready = walking & (self.to.still >= round(30*p['wait']))
        new = s.copy()
        new[ready & (s == REACH)] = LEAP
        new[ready & (s == NEAR)] = MOUNT
        new[ready & (s == EDGE)] = FLIP
        new[(s == LEAP) & (age >= round(30*p['leap']))] = NEAR
        new[(s == MOUNT) & (age >= round(30*p['mount']))] = EDGE
        new[(s == FLIP) & (age >= round(30*p['flip']))] = DONE
        moved = new != s
        self.mark[moved] = t
        self.go[moved & (new != DONE)] = t
        self.to.enter(moved & ((new == NEAR) | (new == EDGE)))
        self.stage = new
        v = np.where(own, np.where((new == REACH) | (new == NEAR) | (new == EDGE), request, 0.), v).astype('f')
        h = np.where(own, lane_heading, h).astype('f')
        # The mix of the flat plan follows the body down to the walker and cannot rise again. After that the walker is alone.
        self.mixed &= (beta > 0.) & (new == REACH)
        beta = np.where(own & ~self.mixed, 0., beta).astype('f')
        return v, h, beta, new.copy()


    def idle(self, t):
        """Decisions since each trial last moved on through the plan."""
        mark = self.mark if self.flat is None else np.where(self.stage < REACH, self.flat.mark, self.mark)
        return t - mark


class Slot:
    """One standing skill for the trials whose stage it serves. Each trial keeps its own clock and landing state."""
    def __init__(self, skill, weights, n):
        self.skill = skill
        self.w = np.asarray(weights, 'f').reshape(-1, skill.nc, 7)       # one set for every trial, or one per trial in training
        self.f = skill.start(n)
        self.peak = np.zeros(n, 'f')
        if skill.spin or skill.sight:
            # A trial stands on the ground at its first decision, so no turn is added from this value.
            self.f['raw'] = np.zeros((n, 2), 'f')

    def act(self, rows, z, q, t, ground):
        f = {k: (x if x is None else x[rows]) for k, x in self.f.items()}
        w = self.w[rows] if len(self.w) > 1 else np.broadcast_to(self.w, (len(rows), self.skill.nc, 7))
        # The fastest upward speed of the centre of mass while this skill has the body. The skill after it may read it.
        self.peak[rows] = np.maximum(self.peak[rows], z[rows][:, :, 9]@MASS/MASS.sum())
        out = self.skill.act(z[rows], q[rows], t, w, f, ground=ground[rows])[0]
        for k, x in f.items():
            if x is not None:
                self.f[k][rows] = x
        return out


def crew(nets=None):
    nets = dict(NETS, **(nets or {}))
    return circuit.crew({k: nets[k] for k in circuit.NETS}), [Skill.read(nets[k]) for k in ('trench', 'mount', 'flip')]


def slots(skills, n):
    return [Slot(s, w, n) for s, w in skills]


def decide(actors, hands, look, plan, z, q, ph, t):
    """One 30 Hz decision for every trial: 21 requested angles and the next clock."""
    start, walker, runner, stop, ease = actors
    v, h, beta, stage = plan.step(z, t)
    o = relay.observe(z, q, v, ph, h)[0]
    first = start.call(driveout.cue(z, q, v, ph, t, plan.p['lead'])[0])
    fast = np.select([(stage == SPRINT)[:, None], ((stage == BRAKE) | (stage == HALT))[:, None], ((stage == WALK) | (stage == RUN))[:, None]],
                     [first, stop.call(o), runner.call(o)], ease.call(o)).astype('f')
    w = walker.call(scan(z, q, v, ph, h)[0])
    ground = look(z)[:, :3]
    rows = np.flatnonzero(stage == EDGE)
    if len(rows):
        # On the box the walker measures its heights from the surface its boots stand on.
        top = np.repeat(ground[rows, 1:].max(1, keepdims=True), 3, 1)
        w[rows] = walker.call(scan(z[rows], q[rows], v[rows], ph[rows], h[rows], heights=top)[0])
    mix = beta[:, None]
    one = np.float32(1)
    nxt = (command(q, w)*(one - mix) + relay.servo(q, fast)*mix).astype('f')
    hz = cadence(v)*(one - beta) + np.where(stage == SPRINT, velocity.freq(v), relay.freq(v))*beta
    clock = (ph + np.float32(2*np.pi/30.)*hz).astype('f')
    # The flip keeps the body after its time is up, so the last stand is the skill's own.
    for k, (slot, mask) in enumerate(zip(hands, (stage == LEAP, stage == MOUNT, stage >= FLIP))):
        rows = np.flatnonzero(mask)
        if len(rows):
            if k == 2 and slot.skill.heft:
                # The flip is told how fast the body left the ground in the jump onto the box.
                slot.f['heft'][rows] = hands[1].peak[rows]
            nxt[rows] = slot.act(rows, z, q, ((t - plan.go[rows])/30.).astype('f'), ground)
            clock[rows] = ph[rows]
    return nxt, clock, dict(pace=v, bearing=h, blend=beta, stage=stage, gate=plan.gate.copy(), measured=plan.mean.copy(),
                            since=(t - plan.mark).astype('i'), raw_walk=w, raw_fast=fast)


def run(c, q, ph, nets=None, flat=True, hold=21, limit=100., iterations=224, corrections=22, threads=4, **kw):
    """One placement per trial. A trial that falls stays in its world to the end."""
    assert HULL == 'arena'
    actors, skills = crew(nets)
    n = len(c)
    plan = Plan(n, flat=flat, **kw)
    hands = slots(skills, n)
    rows = lane(n, plan.p['trench'], plan.p['block'])
    look = Scan(rows)
    ph = ph.astype('f').copy()
    steps = round(limit*30)
    total = hold + steps
    store = {}

    def keep(j, **d):
        for k, x in d.items():
            if k not in store:
                store[k] = np.zeros((n, total + 1, *x.shape[1:]), x.dtype)
            store[k][:, j] = x
    zero = np.zeros(n, 'f')
    blank = np.zeros((n, 21), 'f')
    push = np.zeros((n, 3), 'f')
    last = total
    with Batch(n, threads=threads, iterations=iterations, corrections=corrections) as b:
        b.terrain(rows)
        z = b.reset(c, q)
        assert np.abs(z[:, 0, 1]).max() < 1e-4       # the pelvis starts where the lane's distances are counted from
        for j in range(hold + 1):
            if j:
                z = b.advance(q)
            keep(j, state=z, desired=q, clock=ph, pace=zero, bearing=zero, blend=zero, stage=np.full(n, -1, 'i'), gate=zero, measured=zero,
                 since=np.zeros(n, 'i'), raw_walk=blank, raw_fast=blank, mode=np.full(n, 5, 'i'), impulse=push)
        down = np.zeros(n, 'i')
        for t in range(steps):
            q, ph, record = decide(actors, hands, look, plan, z, q, ph, t)
            z = b.advance(q)
            keep(hold + t + 1, state=z, desired=q, clock=ph, mode=np.zeros(n, 'i'), impulse=push, **record)
            # Stop recording once every trial has finished, has lain on the ground for two seconds
            # or has made no progress through the plan for twenty.
            down = np.where(z[:, 0, 2] < .5, down + 1, 0)
            if ((plan.stage == DONE) | (down >= 60) | (plan.idle(t) >= 600)).all():
                last = hold + t + 1
                break
    store = {k: x[:, :last + 1].copy() for k, x in store.items()}
    store.update(geometry=np.array([HULL]*n), config=c.copy(), phase0=store['clock'][:, 0].copy(), hold=np.full(n, hold, 'i'),
                 speed=np.full(n, plan.p['top'], 'f'), settings=np.tile([30, 120, iterations, corrections], (n, 1)), terrain=rows)
    return store, plan.p
