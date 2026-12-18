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


if __name__=='__main__':
    groups = {'speed': speed, 'memory': memory}
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=groups)
    groups[p.parse_args().group]()
