"""Check the complete sensor -> spike -> setpoint chain on the exact film takes."""
import sys,hashlib,csv,json
from pathlib import Path
import numpy as np
from rollout import *
from nerve import Fly,spike_times
from learning import turn
def check(path):
 f=dict(np.load(path));name=str(f['model']);brain=load(name)
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==str(f['model_sha256'])
 assert isinstance(brain,Fly)and brain.topology==str(f['topology'])=='measured' and np.array_equal(brain.ids,f['root'])
 assert (f['mode']==0).all()
 x,_=sense(f['state'][:-1],f['desired'][:-1],f['speed'],f['clock'][:-1])
 assert np.array_equal(x,f['readings'][1:]),np.abs(x-f['readings'][1:]).max()
 brain.retain=True;counts=f['spikes'][1:];n=len(x)
 for k,s in enumerate(x):
  act=brain.call(s[None])
  assert np.array_equal(aff:=act[0],f['raw'][k+1])
  assert np.array_equal(brain.counts[0],counts[k])
  assert np.array_equal(brain.drive[0],f['drive'][k+1])
  assert np.array_equal(command(f['desired'][k],aff),f['desired'][k+1])
 events=spike_times(f['drive'][1:],brain.offset,brain.ticks)
 assert np.array_equal(events.sum(0),counts)
 assert np.max(events)==1 and np.min(events)==0
 # Decompose the right knee into separate, additive contributions of
 # descending cells before clipping, filtering and joint constraints.
 nd=brain.dims[-2]
 v=counts[:,:,-nd:].astype('f')*(2/brain.ticks)-1.
 value=.5*v[:,0]*brain.p[2][:,6]+.5*v[:,1]*brain.p[2][:,15]
 bias=.5*(brain.p[3][6]+brain.p[3][15])
 raw=value.sum(1)+bias
 err=float(np.max(abs(raw-f['raw'][1:,6])));assert err<1e-6
 pos=np.degrees(f['desired'][:,[3,6,7]])
 nclip=int(((pos<[-38,-4,-32])|(pos>[20,56,12])).sum())
 q=dict(samples=n,nodes=counts.shape[-1],matched_drive=True,matched_sensor_states=True,matched_spikes=True,
        matched_motor_targets=True,knee_contribution_max_abs_error=err,plot_values_clipped=nclip,range_deg=[pos.min(0).tolist(),pos.max(0).tolist()])
 print(path,q)
 return q
if __name__=='__main__':
 d={p:check(p)for p in sys.argv[1:]}
 Path('checks/neural-trace.json').write_text(json.dumps(d,indent=2)+'\n')
