"""Publish selected numerical evaluations. Keep raw trajectories local."""
from results import ROOT,read,save,select
from pathlib import Path
import argparse,json

def speed():
    rows=[]
    for folder,stem,policy,finish in [
        ('speed-velocity','pace-645','velocity',False),('hundred-velocity','pace-645','velocity',True),
        ('clock-full','30hz-1000','clock30',False),('clock-full','60hz-1000','clock60',False)]:
        for row in read('evaluation/'+folder+'/'+stem+'.csv'):
            ok=int(row['passed']) and float(row['peak_lateral_m'])<=.61
            rows.append(dict(test=policy,finish=int(finish),clean=int(ok),
                **select(row,'id passed speed_mps mph time100_s peak_lateral_m air_share strides flights toe_slip_mps motor_fraction nonboot_contacts identical')))
    save('pace',rows)
    rows=[]
    for setting in ('fourpoint','fourpoint-matched','fourpoint-ground'):
      for folder,finish in [(setting,0),(setting+'-100',1)]:
        for row in read('evaluation/'+folder+'/trials.csv'):
            rows.append(dict(setting=setting,finish=finish,**select(row,'id side ready four stagger_m hip_above_shoulders_m drift_mm release_ms front_ms rear_ms rear_first first_second_m lean_150_400ms clean running lane good speed_mps mph time100_s lateral_m identical')))
    save('starts',rows)
    q=json.loads((ROOT/'evaluation/clock-full/report.json').read_text())
    save('motors',[dict(hz=v['rate'],**r)for v in q['tests'].values()for r in v['axis']])

def memory():
    # Publish the paired outcomes only. No trajectories, learning archives
    # or machine-specific metadata enter the small results tables.
    rows = read('evaluation/recall/responses.csv')
    assert len(rows) == 288
    save('recall', [select(r, 'id delay_s erased cue passed uptime signed_travel_m signed_yaw_rad identical_to_go replay') for r in rows])
    base = 'evaluation/matched-grip/'
    report = json.loads((ROOT/base/'report.json').read_text())
    assert report['n'] == 96 and report['seed'] == 684291
    assert report['models']['trace']['sha256'] == report['models']['trace-clear']['sha256']
    assert report['models']['trace-clear']['clear'] and not report['models']['trace']['clear']
    out = []
    for scene in ('dry', 'mild', 'slick', 'ice', 'shove'):
        paired = None
        for model in ('walk', 'plain', 'instant', 'trace', 'trace-clear'):
            data = read(base+model+'-'+scene+'.csv')
            assert [int(x['id']) for x in data] == list(range(96))
            inputs = [select(x,'id command onset low_mu changed impulse') for x in data]
            if paired is None:
                paired = inputs
            assert paired == inputs
            table = report['models'][model]['tests'][scene]
            assert table['replay'] == 96
            assert sum(int(x['pass_120']) for x in data) == table['pass_120']
            assert all(x['replay'] == 'True' for x in data)
            out.extend(dict(scene=scene, model=model, **select(x,
                'id pass_120 fall finish metres steps side slip onset low_mu changed impulse command replay')) for x in data)
    save('grip', out)


def capacity():
    """Publish matched starts separately from each actor's speed search."""
    import hashlib
    root = ROOT/'evaluation'
    records = []
    inputs = {}
    choices = {}
    manifests = []
    for name, policy in (('parent', 'velocity01/1400'), ('same', 'speed02/best'), ('wide', 'speedwide/best')):
        weights = 'runs/'+policy+'.npz'
        for group, seed in (('short', 694721), ('hundred', 409273)):
            folder = 'capacity-'+name+'-'+group
            base = root/folder
            q = json.loads((base/'report.json').read_text())
            assert q['n'] == 48 and q['seed'] == seed and q['controller_checked']
            assert (q['iterations'], q['corrections'], q['geometry']) == (224, 22, 'landing')
            assert (q['acc'], q['guide'], q['t0'], q['batch']) == (1.42, .18, 6.6, 12)
            assert q['finish'] == (group == 'hundred')
            assert q['seconds'] == (24 if q['finish'] else 16.6)
            assert q['model'] == weights
            assert q['model_sha256'] == hashlib.sha256((ROOT/weights).read_bytes()).hexdigest()
            assert q['actor_parameters'] == (43957 if name == 'wide' else 21845)
            assert inputs.setdefault(group, q['starts_sha256']) == q['starts_sha256']
            assert choices.setdefault(name, q['speeds']) == q['speeds']
            assert q['speeds'][0] == 6.45 and q['rate'] == 1
            manifests.append(dict(actor=name, group=group, **{k: q[k] for k in (
                'seed', 'speeds', 'actor_parameters', 'model_sha256', 'starts_sha256', 'seconds', 't0',
                'acc', 'rate', 'guide', 'iterations', 'corrections', 'batch', 'n', 'geometry', 'finish')}))
            for request in q['speeds']:
                key = 'pace-%03d' % round(request*100)
                summary = q['tests'][key]
                n = round(q['seconds']*30)*q['n']
                assert summary['commands_checked'] == n*21 and summary['solver_steps_checked'] == n*4
                cases = read(base/(key+'.csv'))
                gait = {r['id']:r for r in read(base/(key+'-gait.csv'))}
                assert [int(r['id']) for r in cases] == list(range(48))
                assert summary['identical'] == 48
                count = 0
                for r in cases:
                    assert r['identical'] == 'True'
                    ok = int(r['passed'])
                    lane = int(ok and float(r['peak_lateral_m']) <= .61)
                    count += lane
                    if ok:
                        assert gait[r['id']]['passed'] == '1'
                    gaps = {k:gait.get(r['id'], {}).get(k, '') for k in (
                        'gap_step_ms','gap_stance_ms','gap_reach_cm','gap_low_hip_cm')}
                    records.append(dict(actor=name, group=group, request=request, lane=lane,
                        **select(r, 'id passed speed_mps mph time100_s peak_lateral_m air_share strides flights '
                                    'toe_slip_mps motor_fraction nonboot_contacts deepest_sole_mm '
                                    'hip_pitch_near_cap tilt_deg elbow_deg swing_deg identical'), **gaps))
                assert count == summary['in_lane']
    assert inputs['short'] != inputs['hundred']
    save('capacity', records)
    (ROOT/'results/capacity.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


def transfer():
    """Check paired four-point starts and export gait differences per trial."""
    import hashlib
    rows = []
    conditions = {}
    manifests = []
    sources = {}
    for actor in ('single','transfer'):
        for group, seed in (('short',318723), ('hundred',783269)):
            d = ROOT/'evaluation'/('transfer-'+actor+'-'+group)
            meta = json.loads((d/'report.json').read_text())
            spec = meta['config']
            assert spec['n'] == 48 and spec['seed'] == seed
            assert (spec['model'], spec['geometry']) == ('runs/start01/0760.npz', 'landing')
            assert (spec['hold'], spec['t0'], spec['iterations'], spec['corrections']) == (21,3,224,22)
            assert bool(spec['runner']) == (actor == 'transfer')
            assert spec['finish'] == (group == 'hundred')
            assert spec['seconds'] == (23 if spec['finish'] else 13)
            assert conditions.setdefault(group, meta['starts_sha256']) == meta['starts_sha256']
            frozen = select(spec,'top offset ramp gain runner begin transition origin spread variation')
            assert sources.setdefault(actor, frozen) == frozen
            controls = {key: meta[key] for key in ('starts_sha256','model_sha256','runner_sha256',
                                                    'commands_checked','solver_steps_checked')}
            for key in ('model','runner'):
                if spec[key]:
                    assert controls[key+'_sha256'] == hashlib.sha256((ROOT/spec[key]).read_bytes()).hexdigest()
            assert controls['commands_checked'] == 48*21*round(30*spec['seconds'])
            assert controls['solver_steps_checked'] == 48*4*(round(30*spec['seconds'])+spec['hold'])
            manifests.append(dict(actor=actor, group=group, seed=seed, **frozen, **controls))
            trials = read(d/'trials.csv')
            gait = {r['id']:r for r in read(d/'gait.csv')}
            assert [int(r['id']) for r in trials] == list(range(48))
            for r in trials:
                assert r['identical'] == 'True'
                assert int(r['good']) == int(r['clean'] == '1' and r['lane'] == '1')
                gaps = {k:gait.get(r['id'],{}).get(k,'') for k in (
                    'gap_step_ms','gap_stance_ms','gap_reach_cm','gap_low_hip_cm')}
                if int(r['good']):
                    assert all(gaps.values())
                rows.append(dict(actor=actor, group=group, request=spec['top'], **gaps,
                    **select(r, 'id side four ready release_ms last_hand_contact_ms hand_returned rear_ms front_ms rear_first first_second_m '
                                'lean_150_400ms clean running lane good mph speed_mps time10_s time50_s time100_s '
                                'lateral_m hip_pitch_near_cap deepest_sole_mm flight slip peak_motor identical')))
    assert conditions['hundred'] != conditions['short']
    save('transfer', rows)
    (ROOT/'results/transfer.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


def transition():
    """Export the paired walk, sprint, stop and restart trials with their frozen settings."""
    import hashlib
    rows = []
    manifests = []
    for group, runner, brake in (('parent','runs/relay01/0480.npz',.90), ('brake','runs/brake01/best.npz',.90),
                                 ('brake-112','runs/brake01/best.npz',1.12)):
        d = ROOT/'evaluation'/('transition-48-'+group)
        meta = json.loads((d/'results.json').read_text())
        assert (meta['n'], meta['seed'], meta['geometry']) == (48, 927431, 'landing')
        assert (meta['iterations'], meta['corrections']) == (224, 22)
        assert (meta['walk'], meta['run']) == ('runs/nav01/best.npz', runner)
        frozen = select(meta, 'top acc brake low high guide')
        assert frozen == dict(top=5.18, acc=1.42, brake=brake, low=.73, high=1.10, guide=.18)
        for key in ('walk','run'):
            assert meta[key+'_sha256'] == hashlib.sha256((ROOT/meta[key]).read_bytes()).hexdigest()
        decisions = round(30*meta['onsets_s'][-1])
        assert meta['actions_verified'] == 48*21*decisions and meta['physics_steps_verified'] == 48*4*decisions
        manifests.append(dict(group=group, seed=meta['seed'], geometry=meta['geometry'], iterations=meta['iterations'],
            corrections=meta['corrections'], walker=meta['walk'], runner=meta['run'], **frozen, seconds=decisions/30.,
            **select(meta, 'starts_sha256 walk_sha256 run_sha256 actions_verified physics_steps_verified')))
        trials = read(d/'scores.csv')
        assert [int(r['index']) for r in trials] == list(range(48))
        for r in trials:
            rows.append(dict(group=group, brake=brake, id=r['index'], **select(r,
                'passed upright walk_mps run_mps after_mps pause_m still_mps boots restarted_steps flight '
                'peak_side_m travel joint_mm peak_motor_fraction worst_excess_Nm')))
    assert len({m['starts_sha256'] for m in manifests}) == len({m['walk_sha256'] for m in manifests}) == 1
    save('transition', rows)
    (ROOT/'results/transition.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


def stopping():
    """Export the paired hard-stop trials. They share the 48 starts of the transition test."""
    import hashlib
    rows = []
    manifests = []
    net = 'runs/braker02/best.npz'
    shared = json.loads((ROOT/'results/transition.json').read_text(encoding='utf8'))[1]
    for group, brake, handoff, stop in (('gentle', .90, 'request', None), ('alone', 6., 'request', None), ('alone-body', 6., 'body', None),
                                        ('braker', 6., 'body', net), ('braker-hard', 8., 'body', net)):
        d = ROOT/'evaluation'/('stop-48-'+group)
        meta = json.loads((d/'results.json').read_text())
        assert (meta['n'], meta['seed'], meta['geometry']) == (48, 927431, 'landing')
        assert (meta['iterations'], meta['corrections']) == (224, 22)
        assert (meta['walk'], meta['run'], meta['stop'], meta['handoff']) == ('runs/nav01/best.npz', 'runs/brake01/best.npz', stop, handoff)
        frozen = select(meta, 'top acc brake low high guide')
        assert frozen == dict(top=5.18, acc=1.42, brake=brake, low=.73, high=1.10, guide=.18)
        for key in ('walk', 'run') + (('stop',) if stop else ()):
            assert meta[key+'_sha256'] == hashlib.sha256((ROOT/meta[key]).read_bytes()).hexdigest()
        assert (meta['starts_sha256'], meta['walk_sha256'], meta['run_sha256']) == (shared['starts_sha256'], shared['walk_sha256'], shared['run_sha256'])
        decisions = round(30*meta['onsets_s'][-1])
        assert meta['actions_verified'] == 48*21*decisions and meta['physics_steps_verified'] == 48*4*decisions
        manifests.append(dict(group=group, seed=meta['seed'], geometry=meta['geometry'], iterations=meta['iterations'],
            corrections=meta['corrections'], walker=meta['walk'], runner=meta['run'], braker=stop, handoff=handoff, **frozen, seconds=decisions/30.,
            **select(meta, 'starts_sha256 walk_sha256 run_sha256 actions_verified physics_steps_verified'), stop_sha256=meta.get('stop_sha256')))
        trials = read(d/'scores.csv')
        assert [int(r['index']) for r in trials] == list(range(48))
        for r in trials:
            # The four slowing columns are empty for a trial that fell.
            slowing = {k: ('' if r[k] == 'nan' else r[k]) for k in 'entry_mps slow_s slow_m decel_mps2'.split()}
            assert all(slowing.values()) == (r['upright'] == '1') or not any(slowing.values())
            rows.append(dict(group=group, brake=brake, handoff=handoff, id=r['index'], **select(r,
                'passed upright walk_mps run_mps after_mps pause_m still_mps boots restarted_steps flight '
                'peak_side_m travel joint_mm peak_motor_fraction worst_excess_Nm'), **slowing))
    save('stopping', rows)
    (ROOT/'results/stopping.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


# Group, frozen network and the run that produced it. The last group was chosen on development starts before this test.
FLIPS = (('base', 'runs/flip03/best.npz', 19), ('reward', 'runs/cushion01/best.npz', 35), ('units', 'runs/cushion02/best.npz', 36),
         ('hold', 'runs/stick01/0240.npz', 37), ('robust', 'runs/stick02/0200.npz', 38), ('turn', 'runs/spin01/0240.npz', 39),
         ('catch', 'runs/catch01/0180.npz', 40))

def backflip():
    """Export the paired standing-backflip landings. Row 0 of each group is the unvaried start and isn't counted."""
    import hashlib
    import numpy as np
    sha = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    keep = ('flight_seconds takeoff_s landing_s com_gain_m rotation_air_deg whole_body_turn_deg landing_angle final_rotation_deg '
            'min_chest_up settled_seconds contact_elsewhere both_feet_within_75ms other_air_seconds_before first_support_s '
            'longest_second_flight_s max_height_before_m peak_landing_bw landing_flex_m landing_velocity_mps peak_gap_mm '
            'peak_motor_fraction worst_excess_Nm forward_m lateral_m')
    rows, manifests = [], []
    for group, net, run in FLIPS:
        d = ROOT/'evaluation'/('flip-48-'+group)
        meta = json.loads((d/'report.json').read_text())
        proof = json.loads((d/'reproduction.json').read_text())
        assert (meta['network'], meta['task'], meta['count'], meta['seed'], meta['geometry']) == (net, 'flip', 48, 583417, 'landing')
        assert (meta['iterations'], meta['corrections'], meta['steps'], meta['variation']) == (224, 22, 121, 1.)
        assert proof['solver'] == [30, 120, 224, 22] and proof['all_targets_equal'] and proof['all_states_equal']
        assert (proof['network'], proof['network_sha256'], proof['base_policy'], proof['base_sha256']) == (
            net, sha(net), 'runs/walk01/best.npz', sha('runs/walk01/best.npz'))
        assert (proof['trial_count'], proof['policy_batch'], proof['motion_steps']) == (48, 49, 49*4*meta['steps'])
        with np.load(ROOT/net) as q:
            land, turn, catch = (int(q[k]) if k in q else 0 for k in ('land', 'spin', 'catch'))
        assert proof['weights'] == 7*(12+land+turn+8+8*catch)
        trials, soles = read(d/'substeps.csv'), read(d/'landings.csv')
        assert [int(r['id']) for r in trials] == [int(r['id']) for r in soles] == list(range(49))
        flag = lambda v: int({'True': 1, 'False': 0}[v])
        count = dict.fromkeys(('certified', 'clean_bilateral', 'one_flight', 'planted_landing', 'body_hits'), 0)
        for r, s in zip(trials, soles):
            assert r['certified'] == s['certified'] and r['identical'] == 'True'
            row = dict(group=group, id=r['id'], **{k: flag(s[k]) for k in 'certified clean_bilateral one_flight planted_landing soles_ok'.split()},
                       **select(s, 'boot_tilt_deg planted_share loss_of_support_s'), **select(r, keep))
            for k in ('both_feet_within_75ms',):
                row[k] = flag(row[k])
            rows.append(row)
            if int(r['id']):
                for k in count:
                    count[k] += row[k] if k != 'body_hits' else int(r['contact_elsewhere']) > 0
        assert (count['certified'], count['clean_bilateral'], count['one_flight'], count['planted_landing']) == (
            proof['strict'], proof['bilateral'], proof['one_flight'], proof['planted_landing']) and count['certified'] == meta['certified']
        manifests.append(dict(group=group, run=run, network=net, network_sha256=proof['network_sha256'], base_policy=proof['base_policy'],
            base_sha256=proof['base_sha256'], weights=proof['weights'], landing_units=land, turn_units=turn, catch_gains=8*catch, seed=meta['seed'],
            starts=meta['count'], variation=meta['variation'], geometry=meta['geometry'], decision_hz=proof['solver'][0], physics_hz=proof['solver'][1],
            iterations=meta['iterations'], corrections=meta['corrections'], decisions=meta['steps'], solver_steps_verified=proof['motion_steps'],
            **count))
    save('backflip', rows)
    (ROOT/'results/backflip.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


# Group, folder, braking network behind the start and how fast the request falls at the brake point (m/s^2).
COURSE = (('new', 'course-48', 'runs/blockstop03/0560.npz', 3.), ('before', 'course-48-before', 'runs/braker02/best.npz', 3.),
          ('hard', 'course-48-hard', 'runs/blockstop03/0560.npz', 8.))

def course():
    """Export the flat obstacle-course run and its two controls. All three share one set of 48 starts."""
    import hashlib
    sha = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    stations = 'clean start sprint box finish lane fell'.split()
    rows, manifests = [], []
    for group, folder, stop, drop in COURSE:
        meta = json.loads((ROOT/'evaluation'/folder/'report.json').read_text())
        assert (meta['name'], meta['n'], meta['seed'], meta['geometry'], meta['settings']) == (folder, 48, 604187, 'landing', [30, 120, 224, 22])
        assert (meta['hold'], meta['origin'], meta['spread']) == (21, 5.95, .34)
        assert meta['nets'] == dict(start='runs/start01/0760.npz', walk='runs/nav01/best.npz', run='runs/brake01/best.npz',
                                    stop=stop, ease='runs/braker02/best.npz')
        plan = meta['plan']
        assert (plan['drop'], plan['box'], plan['ease'], plan['soft'], plan['line'], plan['timed']) == (drop, 10., 36., 2., 49., 0.)
        assert (meta['box_m'], meta['line_m'], meta['lane_half_m'], meta['sprint_mps']) == ([15., 20.], 48., .61, 4.4)
        for key, path in meta['nets'].items():
            assert meta['sha256'][key] == sha(path)
        decisions = meta['decisions_checked']
        # The motors are held for 21 decisions before the start network takes the body. Those steps are replayed as well.
        assert meta['commands_checked'] == 21*decisions and meta['solver_steps_checked'] == 4*(decisions+48*meta['hold'])
        trials = read('evaluation/'+folder+'/trials.csv')
        assert [int(r['index']) for r in trials] == list(range(48))
        counts = {k: sum(int(r[k]) for r in trials) for k in stations}
        assert counts == meta['counts']
        falls = {}
        for r in trials:
            if int(r['fell']):
                falls[r['fall_stage']] = falls.get(r['fall_stage'], 0)+1
            rows.append(dict(group=group, id=r['index'], **select(r,
                'side clean start sprint box finish lane fell fall_s fall_m fall_stage peak_mps brake_at_m entry_mps slow_s slow_mps2 '
                'stop_at_m stop_s brake_m toe_m heel_m finish_s total_s end_m end_yaw_deg line_side_m line_side_at_m turn_side_m '
                'release_ms first_second_m joint_mm peak_motor_fraction worst_excess_Nm')))
        assert falls == meta['falls_by_stage']
        manifests.append(dict(group=group, seed=meta['seed'], starts=meta['n'], batch=12, geometry=meta['geometry'],
            decision_hz=meta['settings'][0], physics_hz=meta['settings'][1], iterations=meta['settings'][2], corrections=meta['settings'][3],
            hold_decisions=meta['hold'], networks=meta['nets'], sha256=meta['sha256'], starts_sha256=meta['starts_sha256'], plan=plan,
            box_m=meta['box_m'], line_m=meta['line_m'], lane_half_m=meta['lane_half_m'], sprint_mps=meta['sprint_mps'],
            **counts, falls_by_stage=meta['falls_by_stage'], decisions_verified=decisions,
            commands_verified=meta['commands_checked'], solver_steps_verified=meta['solver_steps_checked']))
    assert len({m['starts_sha256'] for m in manifests}) == 1
    save('course', rows)
    (ROOT/'results/course.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


# Stage 3 of the obstacle course. Each control swaps frozen networks and nothing else.
VAULT_SEED = 815263
VAULT_NETS = dict(start='runs/start01/0760.npz', walk='runs/nav01/best.npz', run='runs/brake01/best.npz', stop='runs/blockstop03/0560.npz',
                  ease='runs/braker02/best.npz', trench='runs/trench03/0150.npz', mount='runs/box04/0140.npz', flip='runs/dismount14/0015.npz')
VAULT = (('new', 'vault-48', {}),
         ('narrow', 'vault-48-narrow', dict(trench='runs/trench02/0280.npz', mount='runs/box02/0080.npz', flip='runs/dismount11/0020.npz')),
         ('blind', 'vault-48-blind', dict(flip='checks/flip-blind.npz')),
         ('before', 'vault-48-before', dict(flip='runs/catch01/0180.npz')))


def vault():
    """Export stage 3 of the obstacle course and its three controls. Every group runs the same 48 starts."""
    import hashlib
    import numpy as np
    sha = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    stations = 'clean start sprint box line lane gap mount flip fell'.split()
    # The blind control is the chosen flip with its 21 flight-reading weights at zero and every other weight kept.
    seen, blind = (np.load(ROOT/path)['weights'].reshape(-1, 7) for path in (VAULT_NETS['flip'], VAULT[2][2]['flip']))
    assert seen.shape == blind.shape and not blind[-3:].any() and seen[-3:].any() and (blind[:-3] == seen[:-3]).all()
    rows, manifests = [], []
    for group, folder, swap in VAULT:
        meta = json.loads((ROOT/'evaluation'/folder/'report.json').read_text())
        assert (meta['name'], meta['n'], meta['seed'], meta['start'], meta['geometry'], meta['settings']) == (folder, 48, VAULT_SEED, 'blocks', 'arena', [30, 120, 224, 22])
        assert (meta['hold'], meta['origin'], meta['spread']) == (21, 5.95, .34)
        assert meta['nets'] == dict(VAULT_NETS, **swap)
        plan = meta['plan']
        assert tuple(plan[k] for k in 'drop box ease soft line trench block wait leap mount flip'.split()) == (3., 10., 36., 2., 47., 50., 52., 1.2, 4., 4., 4.)
        assert (meta['stop_box_m'], meta['line_m'], meta['lane_half_m'], meta['sprint_mps']) == ([15., 20.], 48., .61, 4.4)
        assert (meta['trench_m'], meta['box_m']) == ([.45, .30], [.75, .25])
        for key, path in meta['nets'].items():
            assert meta['sha256'][key] == sha(path)
        decisions = meta['decisions_checked']
        # The motors are held for 21 decisions before the start network takes the body. Those steps are replayed as well.
        assert meta['commands_checked'] == 21*decisions and meta['solver_steps_checked'] == 4*(decisions+48*meta['hold'])
        trials = read('evaluation/'+folder+'/trials.csv')
        assert [int(r['index']) for r in trials] == list(range(48))
        counts = {k: sum(int(r[k]) for r in trials) for k in stations}
        assert counts == meta['counts']
        falls = {}
        for r in trials:
            if int(r['fell']):
                falls[r['fall_stage']] = falls.get(r['fall_stage'], 0)+1
            rows.append(dict(group=group, id=r['index'], **select(r,
                'side clean start sprint box line lane gap mount flip fell fall_s fall_m fall_stage last_stage '
                'peak_mps brake_at_m entry_mps stop_at_m stop_s brake_m line_s release_ms first_second_m '
                'gap_toe_m gap_clear_m gap_air_s gap_still_s gap_land_s gap_rest_s '
                'mount_heel_m mount_toe_m mount_air_s mount_still_s mount_land_s mount_rest_s '
                'flip_toe_m flip_air_s flip_turn_deg flip_landing_deg flip_final_deg flip_chest_up flip_clear_m flip_travel_m flip_settled_s '
                'flip_still_s flip_gap_mm flip_land_s flip_rest_s end_m side_m side_at_m seconds joint_mm peak_motor_fraction worst_excess_Nm')))
        assert falls == meta['falls_by_stage']
        manifests.append(dict(group=group, seed=meta['seed'], starts=meta['n'], batch=12, geometry=meta['geometry'],
            decision_hz=meta['settings'][0], physics_hz=meta['settings'][1], iterations=meta['settings'][2], corrections=meta['settings'][3],
            hold_decisions=meta['hold'], networks=meta['nets'], sha256=meta['sha256'], starts_sha256=meta['starts_sha256'], plan=plan,
            stop_box_m=meta['stop_box_m'], line_m=meta['line_m'], lane_half_m=meta['lane_half_m'], sprint_mps=meta['sprint_mps'],
            trench_m=meta['trench_m'], box_m=meta['box_m'], **counts, falls_by_stage=meta['falls_by_stage'], decisions_verified=decisions,
            commands_verified=meta['commands_checked'], solver_steps_verified=meta['solver_steps_checked']))
    assert len({m['starts_sha256'] for m in manifests}) == 1
    save('vault', rows)
    (ROOT/'results/vault.json').write_text(json.dumps(manifests, indent=2)+'\n', encoding='utf8')


if __name__=='__main__':
    groups = {'speed': speed, 'memory': memory, 'capacity': capacity, 'transfer': transfer, 'transition': transition, 'stopping': stopping, 'backflip': backflip, 'course': course, 'vault': vault}
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=groups)
    groups[p.parse_args().group]()
