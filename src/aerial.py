"""Train transient motor skills by rank-based search on complete attempts."""
import argparse,csv,time,json,os
import body
from air import *
from optimize import Evolution
def args():
 p=argparse.ArgumentParser()
 p.add_argument('run');p.add_argument('--task',choices=['flip','jump'],default='jump')
 p.add_argument('--base',default='runs/walk01/best.npz')
 p.add_argument('--seed',type=int,required=True);p.add_argument('--n',type=int,default=96);p.add_argument('--h',type=int,default=91)
 p.add_argument('--updates',type=int,default=380);p.add_argument('--sigma',type=float,default=.46);p.add_argument('--threads',type=int,default=6)
 p.add_argument('--iterations',type=int,default=16);p.add_argument('--corrections',type=int,default=5)
 p.add_argument('--init');p.add_argument('--level',type=float,default=0.)
 p.add_argument('--units',type=int,default=12);p.add_argument('--width',type=float,default=.086);p.add_argument('--span',type=float,default=1.48)
 p.add_argument('--feedback',type=float,default=.23);p.add_argument('--blend',type=float,default=.61)
 p.add_argument('--validate',type=int,default=20);p.add_argument('--repeat',type=int,default=1)
 p.add_argument('--land',type=int,default=0);p.add_argument('--hold',type=float,default=.6);p.add_argument('--spin',type=int,default=0)
 p.add_argument('--catch',type=int,default=0);p.add_argument('--stress',type=float,default=1.)
 return p.parse_args()
def summary(r,k):
 return {name:round(float(q[k]),6)for name,q in r.items()}
def main():
 a=args()
 n=a.n;h=a.h;task=a.task
 assert n%a.repeat==0
 d=ROOT/'runs'/a.run;d.mkdir(exist_ok=False)
 (d/'config.json').write_text(json.dumps(vars(a),indent=2)+'\n')
 rng=np.random.default_rng(a.seed);space=np.random.default_rng(a.seed+252)
 if a.init:
  net,center=Skill.read(a.init)
  more=dict(land=0 if net.land else a.land,hold=a.hold,spin=0 if net.spin else a.spin,catch=0 if net.catch else a.catch)
  if more['land'] or more['spin'] or more['catch']:net,center=net.extend(center,**more)
 else:
  net=Skill(a.base,a.units,a.span,a.width,a.feedback,a.blend,a.land,a.hold,a.spin,a.catch);center=np.zeros(net.ndim)
 es=Evolution(center.ravel(),n//a.repeat,rng,a.sigma)
 best=-1e6;champion=-1e6;candidate=es.m.copy()
 t0=time.time();history=[];episodes=0;checkpoint=d/'best.npz';columns=[]
 print('AERIAL',task,HULL,n,'policies per batch',net.ndim,'weights',net.base)
 net.save(d/'0000.npz',center,task=task,update=0,steps=0,**es.pack())
 with Batch(n,a.threads,a.iterations,a.corrections)as b, Batch(34,min(a.threads,4),a.iterations,a.corrections)as val,(d/'history.csv').open('w',newline='',buffering=1)as fp,(d/'validation.csv').open('w',newline='',buffering=1)as vf:
  writer=csv.writer(fp);vr=csv.writer(vf)
  vr.writerow(['update','id','quality','mean_score','nominal_success','success','feet','stable','body','mean_turn','mean_height','mean_time','max_gap_mm'])
  for it in range(1,a.updates+1):
   at=it/a.updates;level=np.clip((at-.14)/.69,0.,1.)
   # Stress widens the training starts past the tested spread, so the tested spread keeps a margin.
   u=np.clip(a.level+.016*level+.89*level**2.84,0.,1.)*a.stress
   y=es.candidates()
   if a.repeat==1:
    c=setups(n,space,u);c[-3:]=setups(3,space,0.)
    # Leave selected, directly comparable attempts in the last camera.
    y[-1]=es.m;y[-2]=candidate
   else:
    c=np.tile(setups(a.repeat,space,u),(n//a.repeat,1));c[::a.repeat]=setups(n//a.repeat,space,0.)
    y[-1]=es.m;y[-2]=candidate
   w=np.repeat(y,a.repeat,axis=0)
   z,act=perform(b,net,w,c,h)
   r=evaluate(z,act,task,phase=level)
   vals=r['score'].reshape(-1,a.repeat)
   ranking=vals.mean(1)-.24*vals.std(1)
   es.learn(y,ranking)
   k=int(np.argmax(ranking))
   good=float(ranking[k])
   if good>champion:
    champion=good;candidate=y[k].copy()
    net.save(d/'training-best.npz',candidate,task=task,update=it,steps=it*h*n,**es.pack())
   episodes+=n;seconds=time.time()-t0
   if not columns:
    columns=['update','steps','seconds','episodes','difficulty','sigma','sps','quality','average','pass_rate','land_rate','stand_rate','best_slot',*r.keys()]
    writer.writerow(columns)
   s=summary(r,k*a.repeat)
   writer.writerow([it,it*n*h,round(seconds,2),episodes,u,es.sig,int(it*n*h/seconds),good,ranking.mean(),r['success'].mean(),r['feet'].mean(),r['stable'].mean(),k*a.repeat,*s.values()])
   if it in (1,3,5)or it%10==0:
    print(f"{it:04}  {it*n*h/seconds:.0f}/s  score {good:.2f}  mean {ranking.mean():.2f}  std {es.sig:.4f}  height {s['height']:.2f}  air {s['flight']:.2f}  turn {np.degrees(s['rotation']):.0f}  landed {s['feet']:.0f}  gap {s['gap']*1e3:.1f}  pass {r['success'].sum()} / {n}",flush=True)
   if it%a.validate==0 or it in (1,5,10,a.updates):
    V=np.stack([es.m,candidate])
    cfg=setups(17,np.random.default_rng(3664),.75);cfg[0]=setups(1,space,0.)[0]
    x=np.repeat(V,len(cfg),axis=0)
    vz,vact=perform(val,net,x,np.tile(cfg,(2,1)),h)
    m=evaluate(vz,vact,task,1.)
    quality=[]
    for j in range(2):
     sl=slice(j*17,(j+1)*17)
     q={k:v[sl]for k,v in m.items()}
     value=float(q['score'].mean()+.4*q['score'][0]+5.1*q['success'].mean()+1.1*q['success'][0]+.32*q['stable'].mean()-.12*q['score'].std())
     quality.append(value)
     vr.writerow([it,j,round(value,5),q['score'].mean(),q['success'][0],q['success'].mean(),q['feet'].mean(),q['stable'].mean(),q['body'].mean(),np.degrees(q['rotation']).mean(),q['height'].mean(),q['flight'].mean(),q['gap'].max()*1000])
    j=int(np.argmax(quality));select=quality[j]
    net.save(d/f'{it:04d}.npz',V[j],task=task,update=it,steps=it*h*n,**es.pack())
    if select>best:
     best=select;net.save(checkpoint,V[j],task=task,update=it,steps=it*h*n,**es.pack())
    print('TEST',it,'score',round(select,2),'success',int(m['success'][17*j:17*(j+1)].sum()),'of 17','best',round(best,2),flush=True)
 print('FINISH',a.run,episodes,'episodes',it*n*h,'actions',round(time.time()-t0,2),'s')
if __name__=='__main__':main()
