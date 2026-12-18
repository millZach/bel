"""One uninterrupted spiking control take. No walking model or recovery helper."""
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
from rollout import *
from nerve import Fly,spike_times
def collect(policy,conditions,frames,impulse=None):
 assert isinstance(policy,Fly)
 return episode(simulate(policy,*conditions,seconds=frames/30.,threads=1,push=impulse,neural=True),0)
def verify(p,d):
 # Reconstruct every controller decision from spike counts. Trials in this
 # function have no training noise, post-fall assistance or actor changes.
 raw=d['raw'][1:];sp=np.ascontiguousarray(d['spikes'][1:]);K=p.ticks
 predicted=p.decode(sp);err=np.max(np.abs(predicted-raw))
 assert err<2e-6 and d['mode'].max()==0
 computed=command(d['desired'][:-1],predicted)
 maximum=np.max(np.abs(computed-d['desired'][1:]))
 assert maximum<2e-6
 allowed=spike_times(d['drive'][1:],p.offset,K)
 assert allowed.max()==1 and np.array_equal(allowed.sum(0),sp)
 x=d['readings'][1:]
 replayed=p.call(x)
 max_raw_diff=float(np.max(abs(replayed-raw)))
 # BLAS processors may differ for one vector and large matrices near a
 # threshold. Retest separately on each state using the recording batch size.
 if max_raw_diff>2e-6:
  exact=np.vstack([p.call(obs[None])for obs in x]);max_raw_diff=float(np.max(abs(exact-raw)))
 assert max_raw_diff<2e-6,max_raw_diff
 out=sp[:,:,-p.dims[-2]:].astype('f')
 variance=out.std(0);active=np.any(variance>0,0)
 q=metrics(d)
 q.update(spikes=int(sp.sum()),nodes=int(sp.shape[-1]),output_neurons=int(out.shape[-1]),responsive_outputs=int(active.sum()),
  sensor_replay_max_abs_error=max_raw_diff,decoder_max_abs_error=float(err),setpoint_max_abs_error=float(maximum),all_if_events=True,control_switches=0)
 return q
def main():
 p=argparse.ArgumentParser()
 p.add_argument('policy');p.add_argument('dest');p.add_argument('--seed',type=int,default=10762)
 p.add_argument('--seconds',type=float,default=10.);p.add_argument('--speed',type=float,default=.64)
 p.add_argument('--push',type=float,default=0.);p.add_argument('--at',type=int,default=94);p.add_argument('--direction',type=float,default=18.)
 p.add_argument('--variation',type=float,default=.8);a=p.parse_args()
 brain=load(a.policy);theta=np.radians(a.direction);f=np.array([[np.sin(theta),-np.cos(theta),0]],'f')*a.push
 events={a.at:f}if a.push else None
 cond=conditions(1,a.seed,a.speed,variation=a.variation)
 d=collect(brain,cond,round(a.seconds*30),events);q=verify(brain,d)
 path=Path(a.dest);path.parent.mkdir(exist_ok=True,parents=True)
 d.update(model=a.policy,model_sha256=hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
   root=brain.ids,ticks=brain.ticks,topology=brain.topology,order='frame i uses the reading at i-1 and drives motor solve i')
 np.savez_compressed(path,**d)
 note=dict(trial=vars(a),results=q)
 path.with_suffix('.json').write_text(json.dumps(note,indent=2,default=float)+'\n')
 print('TAKE',path,dict((k,q[k])for k in ('metres','steps','hit','spikes','responsive_outputs','decoder_max_abs_error','setpoint_max_abs_error')))
if __name__=='__main__':main()
