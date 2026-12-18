"""Test a neutral, fixed wrist mount for the fitted sprint. No animated
correction, joint resampling, or per-frame value is permitted here."""
from pathlib import Path
import json,sys,numpy as np
def records(path):
 return [json.loads(line)for file in sorted(Path(path).glob('validation-*.jsonl'))for line in file.read_text().splitlines()]
def choose(src,measure,output,count=11):
 p=json.loads(Path(src).read_text())
 bad=sorted([r for r in records(measure)if r['arm_intersections']],key=lambda r:-r['arm_intersections'])
 ids=[];part=set()
 for r in bad:
  assert r['index']==p['shots'][r['frame']]['index']
  s=r['arm_pairs'][0][0]
  if any(abs(k-r['frame'])<4 for k in ids):continue
  if s in part and len(ids)>=int(count)-1:continue
  ids.append(r['frame']);part.add(s)
  if len(ids)>=count:break
 for k in (11,40,64,315):
  if k>=len(p['shots']):continue
  if k not in ids:ids.append(k)
 options=[[11,-3,4],[11,-3,-5],[11,-3,-10],[11,-3,-15],[0,-3,-12],[0,-3,-19],[-8,0,-17]]
 shots=[dict(p['shots'][i],wrist=v,frame_id=i)for v in options for i in ids]
 Path(output).write_text(json.dumps(dict(shots=shots,choices=options,frames=ids),indent=1)+'\n')
 print(len(bad),'contact frames in first pass',ids,len(shots),'tests')
def rank(src,location):
 p=json.loads(Path(src).read_text());frames=p['shots'];q=records(location)
 for w in p['choices']:
  group=[r for r in q if frames[r['frame']]['wrist']==w]
  print(w,'checked',len(group),'remaining',[(frames[r['frame']]['frame_id'],r['arm_intersections'])for r in group if r['arm_intersections']])
def set_wrist(src,output,*w):
 p=json.loads(Path(src).read_text());w=[float(x)for x in w]
 assert len(w)==3
 for shot in p['shots']:shot['wrist']=w
 p['wrist_mount_deg']=w
 Path(output).write_text(json.dumps(p,indent=1)+'\n')
if __name__=='__main__':
 {'choose':choose,'rank':rank,'set':set_wrist}[sys.argv[1]](*sys.argv[2:])
