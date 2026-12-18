"""Measure asymmetry on genuine left and right ground intervals, at 120 Hz.
Exclude the start and incomplete swings. The measured reach is the distance
from ankle to pelvis along the track at initial contact. A negative value
means the ankle was behind the pelvis. Timing is between consecutive strikes.
"""
from body import *
from replay import repeat
from race import ranges
import argparse,json,csv
def analyze(z,t0=4.,hz=120,until=None):
 # Time step contact corresponds to the solution ending on that tick.
 stop=len(z)-1 if until is None else min(len(z)-1,round(until*hz))
 begin=round(t0*hz)
 v=z[:,:,9].astype('d')@(MASS.astype('d')/MASS.astype('d').sum())
 # Weight-normalized vertical reaction integrated over each stance.
 reaction=np.r_[0.,np.diff(v)+(9.81+.015*v[:-1])/hz]/9.81*1000.
 cm=com(z)
 events=[]
 for side,k in enumerate((4,9)):
  contacts=z[:,k,13]>.5
  # Bridge contact chatter of at most two ticks, only if within 6 mm of floor.
  for a,b in ranges(~contacts):
   if a>0 and b<len(z) and b-a<=2 and np.min(z[a:b,k,14:16],1).max()<.006:contacts[a:b]=True
  for a,b in ranges(contacts):
   if a<1 or b>stop or b-a<4:continue
   events.append((a,b,side))
 events.sort();steps=[]
 for j in range(1,len(events)-1):
  a,b,s=events[j];p,q,l=events[j-1];c,d,r=events[j+1]
  k=4+5*s;i=4+5*l
  if p<begin or s==l or s==r or b>c or a<q:continue
  # Full stride segments for heel recovery may exceed the 1st opposite contact.
  m=events[j+2][0] if j+2<len(events) and events[j+2][2]==s else d
  if m<=b or m>stop:continue
  steps.append(dict(side='RL'[s],tick=a,end=b,previous=p,
    step_ms=(a-p)*1000./hz,stance_ms=(b-a)*1000./hz,air_ms=(a-q)*1000./hz,
    step_cm=100.*float(z[p,i,1]-z[a,k,1]),reach_cm=100.*float(z[a,0,1]-z[a,k,1]),
    low_hip_cm=100.*float(z[a:b,0,2].min()),cm_low_cm=100.*float(cm[a:b,2].min()),
    hip_drop_cm=100.*float(z[a,0,2]-z[a:b,0,2].min()),
    ankle_peak_cm=100.*float(z[b:m,k,2].max()),
    knee_peak_cm=100.*float(z[b:m,k-1,2].max()),
    support_bw_ms=float(reaction[a:b].sum()),impact_bw=float(reaction[a:b].max()*hz/1000.),
    lateral_cm=float(z[a,k,0]-z[a,0,0])*100.*(1. if s else -1.)))
 if len(steps)<6:return None,steps
 data={'steps':len(steps)}
 for name in list(steps[0])[4:]:
  p=np.array([j[name]for j in steps])
  means=[]
  for label in 'RL':
   x=p[[j['side']==label for j in steps]]
   if len(x)<2:return None,steps
   means.append(float(x.mean()))
   data[label+'_'+name]=means[-1]
   data[label+'_sd_'+name]=float(x.std())
  data['gap_'+name]=abs(means[0]-means[1])
  data['scatter_'+name]=float(p.std())
  data['adjacent_'+name]=float(abs(np.diff(p)).mean())
 return data,steps
def summary(x):
 names='step_ms stance_ms reach_cm step_cm low_hip_cm ankle_peak_cm support_bw_ms'.split()
 if not x:print('incomplete');return
 print('                right / left    |gap|  step scatter')
 for k in names:print(f'{k:15s} {x["R_"+k]:6.2f} /{x["L_"+k]:6.2f} {x["gap_"+k]:6.2f}    {x["scatter_"+k]:6.2f}')
def writecsv(path,rows):
 with Path(path).open('w',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def print_stats(rows,tag=''):
 if not rows:print(tag,'No valid steps');return
 def avg(k):return np.mean([r[k]for r in rows])
 print(tag,'n',len(rows),'|R-L|',*(k+' %.2f'%avg('gap_'+k) for k in ('step_ms','stance_ms','reach_cm','step_cm','low_hip_cm','support_bw_ms')),
  'sd',round(avg('scatter_step_ms'),2),'adj', round(avg('adjacent_step_ms'),2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('paths',nargs='+');p.add_argument('--t0',type=float,default=4.)
 p.add_argument('--until',type=float);p.add_argument('--out',type=Path)
 a=p.parse_args()
 for path in a.paths:
  v=dict(np.load(path))
  z=repeat(v,True)
  print(path)
  series,steps=analyze(z,a.t0,until=a.until)
  summary(series)
  if series and a.out:
   a.out.mkdir(exist_ok=True,parents=True)
   dest=a.out/(Path(path).parent.name+'-'+Path(path).stem)
   writecsv(dest.with_suffix('.csv'),steps)
   dest.with_suffix('.json').write_text(json.dumps(dict(path=path,from_s=a.t0,until=a.until,metrics=series),indent=2)+'\n')
