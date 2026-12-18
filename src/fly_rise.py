"""Train an independent spiking controller for contact recovery, with no motion clip."""
import os,sys,json,hashlib
from pathlib import Path
import body,center,rise
from nerve import FlyPPO

def install(method):
 if method=='brace':
  import brace
  center.start_pose=brace.start_pose;center.judge=brace.judge;center.rate_command=brace.rate_command
 elif method!='center':raise ValueError(method)
class FilmedRecovery(center.School):
 def step(self,act):
  if hasattr(body,'capture_lanes'):body.network_draw=act[body.capture_lanes]
  return super().step(act)
class RecoveryPPO(FlyPPO):
 def __init__(self,seed,h):super().__init__(seed)
if __name__=='__main__':
 name=sys.argv[1];method=os.getenv('FL_RISE','center');install(method)
 body.observe_flight=True
 rise.Agent=RecoveryPPO;rise.Rise=FilmedRecovery;rise.validate=center.validation
 source=Path(os.getenv('FL_CIRCUIT','fly/circuit.npz'))
 info=dict(circuit=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),method=method,
           bins=int(os.getenv('FL_BINS','12')),topology=os.getenv('FL_TOPOLOGY','measured'),body=body.HULL)
 print('FALL',info,flush=True)
 rise.main()
 (body.ROOT/'runs'/name/'connectome.json').write_text(json.dumps(info,indent=2)+'\n')
