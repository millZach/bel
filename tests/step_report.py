"""Score the frozen sprint against its committed timing tolerances."""
from pathlib import Path
from rhythm import *
import hashlib
def check(folder,key='pace-518',cohort=True):
 f=Path('evaluation')/folder
 path=f/(key+'.csv')
 info=json.loads((f/'report.json').read_text())
 def read(p):
  with p.open()as fp:return list(csv.DictReader(fp))
 trials=read(path);assert len(trials)==info['n']
 assert [int(x['id'])for x in trials]==list(range(info['n']))
 rows=read(f/(key+'-gait.csv'))
 valid={int(r['id'])for r in trials if int(r['passed'])}
 scored=[r for r in rows if int(r['passed'])]
 assert {int(r['id'])for r in scored}==valid and len(scored)==len(valid)
 assert all(r['identical']=='True'for r in trials)
 if cohort:
  assert info['n']==48 and info['seed']==719394
  assert info['model']=='runs/relay01/0480.npz' and key=='pace-518'
  assert (info['iterations'],info['corrections'])==(224,22)
  assert info['t0']==5.1
 if not scored:raise ValueError('No valid runs')
 targets={'gap_step_ms':8.,'gap_stance_ms':8.,'gap_reach_cm':2.,'gap_low_hip_cm':.6}
 result={}
 for k in [*targets,'gap_step_cm','gap_support_bw_ms','scatter_step_ms','adjacent_step_ms','gap_ankle_peak_cm','R_step_ms','L_step_ms']:
  values=np.array([float(row[k])for row in scored])
  result[k]=dict(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.percentile(values,95)),worst=float(values.max()))
 within=sum(all(float(row[k])<v for k,v in targets.items())for row in scored)
 in_lane=sum(float(r['peak_lateral_m'])<=.61 and int(r['passed'])for r in trials)
 verdict=in_lane>=46 and all(result[k]['mean']<v for k,v in targets.items())
 meta=dict(trials=info['n'],seed=info['seed'],passes=len(valid),in_lane=in_lane,all_thresholds_on_one_trial=within,
       targets_for_group_means=targets,metrics=result,meets_checks=verdict,
       source_hashes={q.name:hashlib.sha256(q.read_bytes()).hexdigest()for q in [path,f/(key+'-gait.csv'),f/'report.json']})
 if cohort:assert verdict,meta
 (f/(key+'-review.json')).write_text(json.dumps(meta,indent=2)+'\n')
 print(folder,'all verified',len(trials),'passing',len(valid),'in lane',in_lane,'pass individual thresholds',within)
 for k in targets:print(k,'mean %.2f  p95 %.2f  max %.2f'%tuple(result[k][v]for v in ('mean','p95','worst')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--key',default='pace-518');p.add_argument('--other',action='store_true')
 o=p.parse_args();check(o.folder,o.key,not o.other)
