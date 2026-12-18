"""Use the same environment, resets, exploratory noise and PPO budget as walk01."""
import os,sys,json,hashlib
from pathlib import Path
import body,train
from env import Walk
from nerve import FlyPPO
class FilmedFly(Walk):
 def step(self,act):
  if hasattr(body,'capture_lanes'):body.network_draw=act[body.capture_lanes]
  return super().step(act)
if __name__=='__main__':
 body.observe_flight=True
 train.Agent=FlyPPO
 train.Walk=FilmedFly
 name=sys.argv[1]
 source=Path(os.getenv('FL_CIRCUIT','fly/circuit.npz'))
 print('FIXED',source,hashlib.sha256(source.read_bytes()).hexdigest(),flush=True)
 train.main()
 d=body.ROOT/'runs'/name
 (d/'connectome.json').write_text(json.dumps(dict(circuit=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),bins=int(os.getenv('FL_BINS','12')),topology=os.getenv('FL_TOPOLOGY','measured')),indent=2)+'\n')
