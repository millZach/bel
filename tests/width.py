"""Audit the sprint controls, including their initialization and test replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from body import HULL
from learning import load


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def audit(narrow, wide):
    assert HULL == 'landing'
    first, second = Path(narrow), Path(wide)
    a, b = (json.loads((p/'config.json').read_text()) for p in (first, second))
    assert not a.pop('wide') and b.pop('wide')
    for p, spec in ((first, a), (second, b)):
        assert spec.pop('run') == p.name
    assert a == b and a['init'] == 'runs/velocity01/1400.npz'
    assert (a['seed'], a['n'], a['h'], a['updates']) == (61739, 192, 36, 1000)
    parent = load(a['init'])
    rng = np.random.default_rng(627254)
    sensors = rng.standard_normal((512, 128), dtype='f')
    sensors[:, 0] = rng.uniform(.61, 8.5, len(sensors))
    reference = parent.call(sensors)
    print('initial actor sha256', digest(Path(a['init'])))
    for p, size in ((first, 21845), (second, 43957)):
        initial = load(p/'0000.npz')
        assert sum(x.size for x in initial.p) == size
        for old, new in zip(parent.p, initial.p, strict=True):
            assert np.array_equal(old, new[tuple(slice(n) for n in old.shape)])
            if old.ndim == 2:
                assert not new[old.shape[0]:, :old.shape[1]].any()
        error = float(abs(initial.call(sensors) - reference).max())
        assert error < 1.e-5, error
        with np.load(p/'0000.npz') as state, np.load(a['init']) as original:
            critic = [k for k in original.files if k.startswith('vp')]
            assert sum(original[k].size for k in critic) == 20225
            assert all(np.array_equal(state[k], original[k]) for k in critic)
        print(p.name, 'parameters', size, 'max initial difference', error)
        slate = json.loads((p/'camera/slate.json').read_text())
        assert slate['settings'] == [30, 120, 32, 7] and slate['body'] == HULL
        history = read(p/'history.csv')
        assert [int(r['update']) for r in history] == list(range(1, a['updates']+1))
        assert int(history[-1]['steps']) == a['n'] * a['h'] * a['updates']
        chosen = max(read(p/'validation.csv'), key=lambda r: float(r['score']))
        with np.load(p/'best.npz') as best:
            assert int(best['update']) == int(chosen['update'])
            with np.load(p / ("%04d.npz" % int(best['update']))) as ckpt:
                assert all(np.array_equal(best[k], ckpt[k]) for k in best.files)
        print(p.name, 'episodes', history[-1]['episodes'], 'decisions', history[-1]['steps'],
              'validation pick', chosen['update'], 'sha256', digest(p/'best.npz'))


def check_replay():
    """Small negative controls on actual rollouts, with and without heading."""
    import capacity
    from dash import evaluate
    from rollout import conditions
    from trackmeet import Guide, check_requests

    actor = load('runs/velocity01/1400.npz')
    c, _, phase = conditions(3, 34502)
    pace = np.full((8, 3), .61, dtype='f')
    for gain in (0., .18):
        reader = Guide(gain, capacity.observe) if gain else capacity.observe
        b = evaluate(actor, c, pace, np.zeros_like(pace), phase, 1, False,
                     capacity.servo, reader, capacity.freq, iterations=32, corrections=7)
        if gain:
            b['bearing'][:, 1:] = np.stack(reader.request, axis=1)

        def verify():
            check_requests(actor, b, pace, capacity.servo, capacity.observe,
                           capacity.observe, gain, capacity.freq)
        verify()
        for key in ('impulse', 'mode', 'clock', 'pace', 'desired', 'bearing', 'raw'):
            saved = b[key].copy()
            b[key][0, 2] += 1
            try:
                verify()
            except AssertionError:
                pass
            else:
                raise AssertionError('missed changed ' + key)
            b[key] = saved
        verify()
    print('PASS guided and unguided replay, 14 changed inputs or outputs rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    check_replay()
    if not args.smoke:
        audit('runs/speed02', 'runs/speedwide')
