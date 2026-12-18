"""Audit Bel's 30 second edit against its motion, controller and sound records.

Run after tools/milestone_trace.py has replayed all three solver variants.
Use --inputs before rendering, --frames to include the source PNGs, and
--final to include the edit map, soundtrack and delivered movie.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

from body import com
from learning import load, flip, turn

sys.path.insert(0, str(Path('render').resolve()))
from mux import digest, ledger, verify

PLAN = Path('plans/bel-30.json')
PANEL = Path('frames/bel-30')
TAPES = Path('takes/bel-30')
RATE, COUNT = 30, 900
ORDER = 'trial fall slide walk shove recover run drive start finish'.split()


def read(path):
    return json.loads(Path(path).read_text())


def arrange(plan):
    shots, cuts = plan['shots'], plan['cuts']
    assert plan['fps'] == RATE and len(shots) == COUNT
    assert (plan['width'], plan['height']) == (960, 1080)
    assert [c['tag'] for c in cuts] == ORDER
    assert cuts[-1]['source'] == cuts[-2]['source'] and cuts[-2]['first'] == 0
    assert cuts[-1]['first'] > cuts[-2]['count']
    cursor = 0
    for section, cut in enumerate(cuts):
        assert cut['frame'] == cursor and cut['count'] > 0
        for j in range(cut['count']):
            row = shots[cursor+j]
            assert (row['section'], row['local'], row['tag']) == (section, j, cut['tag'])
            assert row['source'] == cut['source'] and row['index'] == cut['first']+j
        cursor += cut['count']
    assert cursor == COUNT


def neural(tape, meta):
    # Re-evaluate both sensor views in double precision from the frozen
    # weights. Every displayed actor has an independent activation trace.
    n = meta['frames']
    weights = tape['alpha']
    occupied = tape['policy'] != ''
    idle = np.isin(tape['mode'], ['settle', 'set'])
    blend = tape['mode'] == 'blend'
    noisy = tape['mode'] == 'exploring'
    assert np.array_equal(occupied[:, 0], ~idle)
    assert np.array_equal(occupied[:, 1], blend)
    assert (weights >= 0).all() and (weights <= 1).all()
    assert np.array_equal(weights > 0, occupied)
    assert np.allclose(weights.sum(1), (~idle).astype('f'), rtol=0, atol=1e-7)
    layers = [tape[f'layer{i}'] for i in range(4)]
    for layer, size in zip(layers, (128, 96, 80, 21)):
        assert layer.shape == (n, 2, 2, size) and np.isfinite(layer).all()
        assert not layer[~occupied].any()
    sensors = layers[0][occupied]
    assert np.array_equal(flip(sensors[:, 0]), sensors[:, 1])
    assert set(tape['policy'][occupied]) == set(meta['models'])
    error = 0.
    for name, model in meta['models'].items():
        assert digest(name) == model['sha256']
        actor = load(name)
        mask = tape['policy'] == name
        assert int(mask.sum()) == model['samples'] and actor.sym
        values = sensors[tape['policy'][occupied] == name].astype('d')
        for i in range(3):
            values = values @ actor.p[2*i].astype('d') + actor.p[2*i+1].astype('d')
            if i < 2:
                values = np.tanh(values)
            error = max(error, float(abs(values-layers[i+1][mask]).max()))
    assert error < 1e-5, error
    reflected = turn(layers[-1][:, :, 1].reshape(-1, 21)).reshape(n, 2, 21)
    output = .5*(layers[-1][:, :, 0]+reflected)
    assert np.array_equal(output, tape['combined'])
    command = (weights[:, :, None]*output).sum(1)
    # The first two cuts include action noise added after the network.
    assert np.array_equal(command[~noisy], tape['raw'][~noisy])
    assert np.all(np.any(tape['raw'][noisy] != command[noisy], axis=1))
    assert Counter(tape['mode']) == meta['mode']
    return error


def race_check(plan, data, tape, distance, hold):
    path = Path(plan['cuts'][-1]['source']).with_name('trials.csv')
    with path.open() as stream:
        trial = next(csv.DictReader(stream))
    assert int(trial['id']) == int(data['slot']) == 0 and int(trial['good']) == 1
    assert float(trial['time100_s']) == plan['time100_s']
    assert abs(float(trial['mph'])-plan['speed_mph']) < 1e-6
    # The displayed result is timed at 120 Hz. Cross-check the crossing
    # using only the 30 Hz records available to the compositor.
    k = np.flatnonzero(distance >= 100.)[0]
    assert distance[k-1] < 100 <= distance[k]
    time = (k-1-hold+(100.-float(distance[k-1]))/float(distance[k]-distance[k-1]))/RATE
    assert abs(time-plan['time100_s']) < .001
    assert k in tape['index'] and not data['impulse'].any()
    assert np.all(data['state'][hold, [4, 9, 6, 11], 13] > .5)
    assert np.all(data['state'][hold+1:, [6, 11], 13] < .5)
    for j, index in enumerate(tape['index']):
        t = (int(index)-hold-1)/RATE
        u = (t-float(data['begin']))/float(data['transition'])
        mode = 'set' if index <= hold else 'drive' if u <= 0 else 'sprint' if u >= 1 else 'blend'
        assert tape['mode'][j] == mode
        if mode == 'blend':
            assert abs(tape['alpha'][j, 1]-u*u*(3-2*u)) < 2e-7
            assert list(tape['policy'][j]) == [str(data['model']), str(data['runner'])]
        if mode in ('sprint', 'drive'):
            assert tape['policy'][j, 0] == str(data['runner' if mode == 'sprint' else 'model'])
    return dict(seconds=plan['time100_s'], seconds_30hz=float(time),
                crossing_frame=next(i for i, r in enumerate(plan['shots'])
                                    if r['tag'] == 'finish' and r['index'] == k))


def sound(plan, sources):
    report = read('media/work/bel-30.json')
    assert report['frames'] == COUNT and report['seconds'] == COUNT/RATE
    assert report['inputs'] == {p: digest(p) for p in sources}
    audio = 'media/work/bel-30.wav'
    assert report['sha256'] == digest(audio)
    rate, signal = wavfile.read(audio)
    assert rate == 48000 and signal.shape == (COUNT*rate//RATE, 2)
    assert np.isfinite(signal).all() and abs(signal).max() < 1.
    assert abs(signal[[0, -1]]).max() < .0001
    sounds = Counter()
    seen = set()
    for event in report['events']:
        frame, body, kind = event['frame'], event['body'], event['event']
        assert 0 <= frame < COUNT and abs(event['time_s']-frame/RATE) < 1e-6
        row = plan['shots'][frame]
        path, index = row['source'], row['index']
        assert event['source'] == path and event['index'] == index
        assert (frame, body) not in seen
        seen.add((frame, body))
        if kind == 'shove':
            assert body is None and np.linalg.norm(sources[path]['impulse'][index]) > .1
        else:
            assert index > 0 and body is not None
            contact = sources[path]['state'][:, body, 13]
            assert contact[index-1] < .5 < contact[index]
            assert (kind in ('foot', 'landing')) == (body in (4, 9))
        sounds[kind] += 1
    assert sounds['shove'] == 2 and sounds['impact'] >= 2 and sounds['foot'] > 0
    return dict(counts=dict(sounds), samples=len(signal), sha256=report['sha256'])

def inputs(plan):
    arrange(plan)
    sources, meta, expected = {}, {}, []
    counts = Counter()
    ticks = 0
    error = 0.
    for cut in plan['cuts']:
        path = cut['source']
        assert cut['sha256'] == digest(path)
        if path in sources:
            assert cut['tag'] == 'finish'
            continue
        with np.load(path) as f:
            data = sources[path] = {k: f[k] for k in f.files}
        tag = cut['tag']
        m = meta[path] = read(TAPES/(tag+'.json'))
        assert m['source'] == path and m['source_hash'] == cut['sha256']
        assert m['trace_hash'] == digest(m['trace'])
        rows = [r for r in plan['shots'] if r['source'] == path]
        ix = np.array([r['index'] for r in rows])
        assert m['frames'] == len(ix) and len(set(ix)) == len(ix)
        with np.load(m['trace']) as f:
            tape = {k: f[k] for k in f.files}
        assert str(tape['source']) == path and np.array_equal(tape['index'], ix)
        assert np.array_equal(tape['desired'], data['desired'][ix])
        if tag == 'trial':
            assert int(data['lane']) == 0 and (data['trial'] == 1).all()
            assert np.array_equal(data['at'], ix)
        else:
            assert np.array_equal(tape['raw'], data['raw'][ix])
        assert m['solver_ticks'] == 4*(len(data['state'])-int(tag != 'trial'))
        ticks += m['solver_ticks']
        counts.update(tape['mode'].tolist())
        error = max(error, neural(tape, m))
        hold = int(data.get('hold', 0))
        position = com(data['state'])
        distance = position[hold, 1]-position[:, 1]
        if tag == 'start':
            race = race_check(plan, data, tape, distance, hold)
        if tag == 'recover':
            modes = np.array(['walking', 'settle', 'rising'])
            assert np.array_equal(modes[data['mode'][ix].astype(int)], tape['mode'])
        if tag in ('run', 'drive'):
            assert np.any((data['state'][ix, 4, 13] < .5) & (data['state'][ix, 9, 13] < .5))
        for j, row in enumerate(rows):
            k = row['index']
            a = max(hold, k-RATE)
            speed = RATE*float(distance[k]-distance[a])/(k-a) if k > a else 0.
            assert abs(row['speed_mps']-speed) < 1e-6
            assert abs(row['distance_m']-distance[k]) < 1e-6
            assert row['elapsed_s'] == (k-hold)/RATE
            knees = np.degrees(data['desired'][max(0, k-60):k+1, [15, 6]])
            assert ((knees >= -1.) & (knees < 150.)).all()
            expected.append(dict(frame=len(expected), source=path, index=k, tag=row['tag'],
                                 trace=m['trace'], trace_index=j, activity=str(tape['mode'][j])))
    assert len(sources) == 9 and len(expected) == COUNT and sum(counts.values()) == COUNT
    assert counts['set'] == 22 and counts['settle'] == 15 and counts['blend'] == 45
    report = dict(plan=digest(PLAN), frames=COUNT, decisions=COUNT-counts['set']-counts['settle'],
                  phases=dict(counts), source_trials=len(sources), replay_ticks=ticks,
                  actor_evaluations=sum(a['samples'] for m in meta.values() for a in m['models'].values()),
                  worst_layer_error=error, race=race, audio=sound(plan, sources))
    return report, expected


def panels(expected):
    rows = ledger(PANEL)
    assert sorted(rows) == list(range(COUNT))
    margins = []
    for frame in expected:
        i = frame['frame']
        r = rows[i]
        assert r['source'] == frame['source'] and r['index'] == frame['index']
        assert digest(PANEL/f'frame_{i:05d}.png') == r['sha256']
        frame['output_sha256'] = r['sha256']
        assert not r['detached'] and r['reach'] > 0 and r['tube_end'] < .0002, i
        assert max(r['angle'], r['axis']) < .0002 and r['ankle'] < .006, i
        assert not r['arm_intersections'] and not r['arm_pairs'], (i, r['arm_pairs'])
        # The sliding-feet insert deliberately excludes the upper body.
        visible = r['limits'][:3] if frame['tag'] == 'slide' else r['limits']
        margins.append(min(visible))
        assert min(visible) > .03, (i, visible)
        if frame['activity'] == 'set':
            assert max(abs(r['gloveL']), abs(r['gloveR'])) < .002, i
        if frame['tag'] in ('start', 'finish') and frame['activity'] != 'set':
            assert min(r['gloveL'], r['gloveR']) > 0, i
    worst = min(rows.values(), key=lambda r: r['floor'])
    return dict(verified=len(rows), smallest_margin=min(margins), floor_min_m=worst['floor'],
                floor_part=worst['minpart'], floor_frame=worst['frame'],
                max_ankle_error_m=max(r['ankle'] for r in rows.values()),
                detached=sum(r['detached'] for r in rows.values()),
                arm_intersections=sum(r['arm_intersections'] for r in rows.values()))


def movie(expected, report):
    proof = read('checks/bel-30-edit/verification.json')
    assert proof['plan'] == report['plan'] and proof['frames'] == expected
    record = read('media/bel-30.json')
    assert proof['source_video'] == digest(record['source'])
    master = read('media/work/bel-30.mix.json')
    assert master['source_sha256'] == report['audio']['sha256']
    assert digest(record['music']) == master['sha256']
    assert master['final'] == record['audio'] and record['audio']['input_tp'] <= -1.4
    assert record['complete_decode_frames'] == COUNT
    path = Path('media/bel-30.mp4')
    assert digest(path) == record['sha256']
    info = verify(path, COUNT, 1920, 1080, audio=True)
    assert info == record['format']
    assert all(abs(float(v['duration'])-COUNT/RATE) < .001 for v in info['streams'])
    return dict(sha256=record['sha256'], frames=COUNT, bytes=path.stat().st_size, levels=record['audio'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    for key in ('inputs', 'frames', 'final'):
        stage.add_argument('--'+key, action='store_const', const=key, dest='stage')
    mode = parser.parse_args().stage
    result, expected = inputs(read(PLAN))
    if mode != 'inputs':
        result['rig'] = panels(expected)
    if mode == 'final':
        result['movie'] = movie(expected, result)
    output = Path('checks')/f'bel-30-{mode}.json'
    output.write_text(json.dumps(result, indent=2)+'\n')
    print('PASS', output, json.dumps(result))
