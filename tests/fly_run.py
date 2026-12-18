"""Audit every filmed motor target and the fixed circuit at each saved checkpoint."""
import sys,hashlib,csv,json
from pathlib import Path
import numpy as np
from env import command,rest
from learning import load
from nerve import Fly,spike_times
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from read_camera import stream,camera

def audit(run,partial=False):
 d,info=camera(run)
 folder=d.parent
 def config(path):
  c=json.loads((path/'config.json').read_text())
  del c['run'];return c
 c=config(folder)
 assert config(folder.parent/'walk01')==c
 meta=folder/'connectome.json'
 source=json.loads(meta.read_text()).get('circuit') if meta.exists() else 'fly/circuit.npz'
 if meta.exists():assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==json.loads(meta.read_text())['sha256']
 graph=dict(np.load(source))
 init=load(folder/'0000.npz')
 expected=Fly(graph,c['seed'],topology=init.topology)
 assert all(np.array_equal(u,v) for u,v in zip(init.p,expected.p))
 assert np.array_equal(init.wa,expected.wa) and np.array_equal(init.wb,expected.wb)
 lanes=np.array(info['lanes']);m=len(lanes)
 saved={}
 for path in sorted(folder.glob('[0-9][0-9][0-9][0-9].npz'))+[folder/'best.npz']:
  policy=load(path)
  for k in ('wa','wb','ids','offset','shuffle','gain1','gain2','ticks','topology'):
   assert np.array_equal(getattr(policy,k),getattr(expected,k)),(path,k)
  if path.stem!='best':saved[int(path.stem)]=policy
 history=list(csv.DictReader((folder/'history.csv').open()))
 H=c['h'];T=c['updates']*H
 peak=0.;last=0;signals=0;events=0;slots=0;previous=rest(m)
 rng=np.random.default_rng(c['seed'])
 scale=np.array([.65,.73,.62]+[1.,.89,.66,1.,.89,.72,.8,.6,.79]*2,'f')
 for a,b,rec in stream(run,True):
  assert a%H==0 and b%H==0
  st=rec['start'];sp=rec['spikes'];want=rec['desired'];noise=rec['exploratory'];mu=rec['prediction']
  assert sp.shape==(b-a,m,2,len(init.ids)) and sp.dtype==np.uint8 and sp.max()<=init.ticks
  assert np.isfinite(mu).all() and np.isfinite(noise).all()
  events+=int(sp.sum(dtype=np.int64));slots+=int(sp.size)
  before=np.concatenate((previous[None],want[:-1]));before[st]=rec['initial'][st]
  assert np.array_equal(command(before,noise),want),a
  previous=want[-1]
  for step in range(a//H,b//H):
   l=step*H-a;r=l+H
   sd=scale*float(history[step]['sigma'])
   draw=rng.standard_normal((H,c['n'],21),dtype='f')[:,lanes]
   assert np.array_equal(mu[l:r]+sd*draw,noise[l:r]),(step,'noise')
   if step in saved:
    brain=saved[step];y=brain.decode(sp[l:r].reshape(H*m,2,len(brain.ids)))
    error=float(np.abs(y-mu[l:r].reshape(H*m,21)).max())
    assert error<2e-6,(step,error)
    peak=max(error,peak);signals+=H*m
  last=b
 report=dict(run=run,topology=init.topology,updates=last//H,frames_per_world=last,worlds=len(lanes),
    actor_parameters=sum(p.size for p in init.p),signed_edges=int(np.count_nonzero(init.wa)+np.count_nonzero(init.wb)),
    verified_motor_frames=last*m,verified_noise_draws=last*m*21,counts=slots,total_model_spikes=events,
    matching_initial_weights=True,matched_training_config=True,verified_checkpoints=len(saved)+1,
    decoded_frames_after_saved_weights=signals,maximum_decoding_error=peak,all_setpoints_bit_exact=True)
 if not partial:
  assert last==T and signals==H*m*(len(saved)-1)
  assert int(history[-1]['steps'])==T*c['n']
  with np.load(folder/'best.npz')as best:report['best_update']=int(best['update'])
  q=load(folder/'best.npz')
  assert all(np.array_equal(u,v)for u,v in zip(q.p,saved[report['best_update']].p))
  assert not np.array_equal(init.p[0],q.p[0]) and not np.array_equal(init.p[2],q.p[2])
  (folder/'circuit-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('PASS',report)
if __name__=='__main__':audit(sys.argv[1],'--partial'in sys.argv)
