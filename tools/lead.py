"""Leave space ahead of the athlete. Only the optical target moves.
Keep the same source index, focus height, lamps and body geometry."""
from pathlib import Path
import json,math,sys
def direct(src,dst):
 plan=json.loads(Path(src).read_text())
 for i,s in enumerate(plan['shots']):
  c=s['camera'];a=math.radians(c['yaw'])
  u=min(1.,max(0.,(i-17.)/91.));u=u*u*(3.-2.*u)
  lead=.19+.272*u
  c['focus'][0]+=lead*math.cos(a)
  c['focus'][1]-=lead*math.sin(a)
  s['pan']=.08-.21*u
 Path(dst).write_text(json.dumps(plan,indent=1)+'\n')
if __name__=='__main__':direct(*sys.argv[1:])
