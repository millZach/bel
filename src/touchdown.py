"""Measure how a pair of boots arrives and settles, from recorded poses only.

Use the first supported sample of each boot, not the most flattering
orientation in a later frame. The 30 Hz values guide training. Only 120 Hz
replays are used to grade a physical attempt.
"""
import numpy as np


def measure(z, landing, hz):
    z = np.asarray(z)
    landing = np.asarray(landing)
    if z.ndim != 4 or z.shape[2:] != (12, 24) or hz not in (30, 120):
        raise ValueError("expected (batch, time, 12, 24) at 30 or 120 Hz")
    n, steps = z.shape[:2]
    if (landing.shape != (n,) or not np.issubdtype(landing.dtype, np.integer)
            or (landing < 0).any() or (landing >= steps).any()):
        raise ValueError("invalid touchdown indices")
    boot = z[:, :, (4, 9)]
    up = 1. - 2. * np.square(boot[..., 4:6]).sum(-1)
    tilt = np.degrees(np.arccos(np.clip(up, -1., 1.)))
    sole = boot[..., 14:16]
    contact = (boot[..., 13] > .5) & (sole.min(-1) <= .008)
    # A frame with no contact at all is a possible rebound. A missing
    # support lasting under 50 ms is reported but doesn't veto the attempt.
    age = np.arange(steps)[None, :] - landing.astype(np.int64)[:, None]
    soon = (age >= 0) & (age < .075 * hz)
    hits = soon[..., None] & contact
    landed = hits.any(1)
    first = hits.argmax(1)
    first_tilt = tilt[np.arange(n)[:, None], first, np.arange(2)]
    worst = np.where(landed, first_tilt, 180.).max(1)
    # Count both feet together for the interval from 100 to 400 ms.
    # A narrow toe or heel edge can't count as a planted sole.
    window = (age >= .10 * hz) & (age < .40 * hz)
    planted = (contact & (tilt <= 16.) & (sole.max(-1) <= .055)).all(2)
    hold = (window & planted).sum(1) / round(.30 * hz)
    # A smooth score still distinguishes small improvements when the boots
    # remain almost vertical or only one of them is loaded.
    level = np.maximum(0., 1. - tilt / 120.)
    quality = (level * contact).mean(2)
    settling = (quality * window).sum(1) / round(.30 * hz)
    empty = (age > 0) & ~contact.any(2)
    t = np.arange(steps)[None, :]
    missing = t - np.maximum.accumulate(np.where(empty, -1, t), axis=1)
    gap = missing.max(1) / hz
    full = window.sum(1) == round(.30 * hz)
    passed = full & (worst <= 45.) & (hold >= .60) & (gap < .05)
    return dict(boot_tilt_deg=worst, planted_share=hold, sole_quality=settling,
                loss_of_support_s=gap, soles_ok=passed)


def landing_bonus(r, m, task, phase):
    """Return an extra training reward, leaving the earlier scores untouched."""
    if task == 'flip':
        ready = np.clip((np.minimum(r['axis_turn'], r['rotation']) - 3.9) / 1.1, 0., 1.)
    elif task == 'jump':
        ready = np.clip((r['height'] - .10) / .15, 0., 1.)
    else:
        raise ValueError(task)
    # Reward a whole turn before rewarding how the feet meet the floor.
    # A second jump sometimes came well after the first 0.4 s of support.
    first = np.clip((110. - m['boot_tilt_deg']) / 93., 0., 1.)
    smooth = np.exp(-10. * m['loss_of_support_s'])
    settle = 3.2 * first + 3.8 * m['sole_quality'] + 1.6 * m['planted_share']
    settle += 2.2 * smooth + 1.5 * m['soles_ok'] + 1.1 * r['stable']
    return (.75 + .25 * phase) * ready * r['feet'] * settle
