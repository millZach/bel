"""Recompute the full, closed-loop skill test from the frozen weights, then
replay every saved motor target through independent single-tick solves. Keep
the exact inference batch shape to reproduce BLAS accumulation order."""
from gym import *
import hashlib
def verify(folder):
 d=Path(folder);m=json.loads((d/'report.json').read_text());net,w=Skill.read(m['network'])
 n=int(m['count'])+1;g=np.random.default_rng(m['seed']);task=m['task']
 cfg=setups(n,g,m['variation']);cfg[0]=setups(1,g,0.)[0]
 with Batch(n,1,m.get('iterations',16),m.get('corrections',5))as b:
  r=perform(b,net,w,cfg,m['steps'],True)
 points=solve(r,1)
 for name in m['clips']:
  path=d/(name+'.npz')
  with np.load(path)as q:
   assert str(q['model'])==m['network'];i=int(q['slot'])
   assert all(np.array_equal(q[k],a[i])for k,a in r.items())
   assert np.array_equal(points[i],repeat(dict(q),True))
 rows=[detail(episode(r,j),task,v)for j,v in enumerate(points)]
 data=list(csv.DictReader((d/'substeps.csv').open()))
 assert len(data)==len(rows)
 for first,second in zip(data,rows):
  for key,value in second.items():
   if key in first:assert str(value)==first[key],(key,value,first[key])
 subset=rows[1:]
 valid=[x for x in subset if x['certified']]
 if 'certified'in m:assert int(m['certified'])==len(valid)
 # Sustained, intentional take-off and a bilateral return are separate
 # from the strict benchmark to expose one-foot touchdowns and rebounds.
 for row in rows:
  row['clean_bilateral']=bool(row['certified'] and row['both_feet_within_75ms'] and row['other_air_seconds_before']<.05
    and (task!='flip' or row['whole_body_turn_deg']>255.))
  row['one_flight']=bool(row['clean_bilateral'] and row['longest_second_flight_s']<.05
   and row['max_height_before_m']<.025 and row['first_support_s'] is not None and row['first_support_s']<.05)
 def stats(group,keys):
  out={}
  if not group:return out
  for key in keys:
   v=[q[key]for q in group if q[key]is not None]
   if v:out[key]=dict(mean=float(np.mean(v)),min=float(min(v)),max=float(max(v)),p95=float(np.percentile(v,95.)))
  return out
 keys=['com_gain_m','flight_seconds','rotation_air_deg','whole_body_turn_deg','final_rotation_deg','peak_landing_bw',
   'landing_flex_m','peak_gap_mm','landing_impulse_50ms_bw_s','landing_velocity_mps','settled_seconds','flight_acceleration_mps2']
 recap=dict(network=m['network'],network_sha256=hashlib.sha256(Path(m['network']).read_bytes()).hexdigest(),
   base_policy=net.base,base_sha256=hashlib.sha256(Path(net.base).read_bytes()).hexdigest(),
   task=task,weights=net.ndim,policy_batch=n,solver=r['settings'][0].tolist(),all_targets_equal=True,all_states_equal=True,
   trial_count=len(subset),nominal=rows[0],motion_steps=int(points.shape[1]-1)*n,strict=len(valid),
   bilateral=sum(v['clean_bilateral']for v in subset),one_flight=sum(v['one_flight']for v in subset),all_stats=stats(subset,keys),success_stats=stats(valid,keys))
 (d/'reproduction.json').write_text(json.dumps(recap,indent=1,default=float)+'\n')
 q=rows[0]
 print(d,task,n,'exact closed-loop trials',recap['motion_steps'],'solver ticks',len(valid),'strict plus nominal',q['certified'])
 print('nominal, vertical m %.3f, air s %.3f, airborne %.2f°, shoulder-to-boot turn %.2f°, peak %.2f BW, sink %.3f m'%
  (q['com_gain_m'],q['flight_seconds'],q['rotation_air_deg'],q['whole_body_turn_deg'],q['peak_landing_bw'],q['landing_flex_m']))
if __name__=='__main__':
 import sys
 for f in sys.argv[1:]:verify(f)
