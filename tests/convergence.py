"""Test whether handedness survives tighter convergence on the same trial.
Run the same closed-loop actor at all sweep points, retaining every model
and physics setting with the metrics."""
from trackmeet import *
from rhythm import analyze,writecsv,print_stats
import importlib
def sweep(model,style,name,n,seed,speed,guide,acc,seconds,t0,settings,rate,threads):
 d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
 meta=locals().copy();meta.pop('d')
 (d/'settings.json').write_text(json.dumps(meta,indent=1)+'\n')
 actor=load(model)
 mod=importlib.import_module(style)
 reader=mod.observe if style=='relay' else scan
 c,s,phase=conditions(n,seed)
 t=np.arange(round(seconds*30))/30.
 v=np.broadcast_to(np.minimum(speed,.61+np.maximum(0.,t-.38)*acc)[:,None],(len(t),n)).astype('f')
 for pair in settings:
  vel,pos=map(int,pair.split('/'))
  ctrl=Guide(guide,reader)
  b=dash.evaluate(actor,c,v,np.zeros_like(v),phase,threads,False,mod.servo,ctrl,lambda x:mod.freq(x)*rate,
      iterations=vel,corrections=pos)
  b['bearing'][:,1:]=np.stack(ctrl.request,axis=1)
  z=solve(b,threads);passed=[];rows=[];speeds=[]
  for i,x in enumerate(z):
   f=episode(b,i);w=lane(f,x,False,t0);q,steps=analyze(x,t0)
   if q and w['passed']:
    passed.append(q);speeds.append(w['speed_mps'])
   rows.append(dict(trial=i,success=w['passed'],speed=w['speed_mps'],metrics=q))
   if i==0:
    write(d/f'{vel}-{pos}.npz',b,i,slot=0,model=model,command_speed=speed,rate=rate,style=style,acc=acc,guide=guide)
  print_stats(passed,f'{vel}/{pos} {np.mean(speeds) if speeds else 0.:.3f} m/s')
  (d/f'{vel}-{pos}.json').write_text(json.dumps(rows)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('style');p.add_argument('name')
 p.add_argument('--n',type=int,default=6);p.add_argument('--seed',type=int,default=3592)
 p.add_argument('--speed',type=float,default=5.);p.add_argument('--seconds',type=float,default=10.4)
 p.add_argument('--acc',type=float,default=1.18);p.add_argument('--guide',type=float,default=.18)
 p.add_argument('--t0',type=float,default=4.6)
 p.add_argument('--settings',nargs='+',default=['16/5','24/6','32/8','48/10','64/12','96/14'])
 p.add_argument('--threads',type=int,default=1);p.add_argument('--rate',type=float,default=1.)
 sweep(**vars(p.parse_args()))
