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

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['speed'])
    if p.parse_args().group=='speed':speed()
