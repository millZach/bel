"""Prespecified evaluation. The test seeds must never select a checkpoint."""
from rollout import *
from pathlib import Path
from tuning import push_data
import argparse,hashlib,json,csv,sys,time
N=96
SEED=773981
FALL_SEED=839527
WALK_SECS=7
RISE_SECS=11
def inputs(n,seed):
 c,s,p=conditions(n,seed,low=.54,high=.72)
 headings=2*np.pi*(np.arange(n)+.25)/n
 impulse=np.stack((np.sin(headings),-np.cos(headings),np.zeros(n)),1).astype('f')
 return c,s,p,impulse
def summarize(rows):
 d=dict(n=len(rows))
 for k in ('success','other','hit','finish','recovered','resumed','inverted'):
  d[k]=int(sum(r[k]for r in rows))
 for k in ('metres','steps','lateral','velocity','mean_swing','command','stance_drift','contact_speed','max_pivot_gap','min_hip'):
  v=np.array([r[k] for r in rows]);d['mean_'+k]=float(np.mean(v))
  if k in ['max_pivot_gap','stance_drift','lateral']:d['max_'+k]=float(np.max(v))
 for k in ('resume_s','after','new_steps'):
  v=[r[k]for r in rows if r['resumed']]
  d['median_'+k]=float(np.median(v)) if v else None
 flat=np.asarray([x['stance_drift'] for x in rows if x['has_plant']])
 d['median_drift_mm']=float(np.median(flat)*1000)if len(flat)else None
 d['lower_sole_mm']=min(float(x['min_sole'])for x in rows)*1000
 return d
def evaluate(b,index):
 row=episode(b,index);res=metrics(row)
 events,plant=footfalls(row)
 t=np.flatnonzero((row['mode'][1:]==0)&(row['mode'][:-1]>=2))+1
 new=sum(1 for a in events if len(t) and a[2]>t[0])
 res.update(id=index,command=float(row['speed']),new_steps=new,has_plant=int(bool(plant)),
  resumed=int(res['recovered'] and new>=2),inverted=int(up(row['state'][:,1]).min()<-.55),
  boots_min=int(row['state'][:,[4,9],13].sum(1).min()),turn_deg=0.)
 q=row['state'][-1,0,3:7];res['turn_deg']=float(np.rad2deg(np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1.-2.*(q[2]**2+q[3]**2))))
 return res
def record(dest,label,group,n,path,recovery,back,threads=1):
 rows=[evaluate(group,i)for i in range(n)]
 if recovery:
  from regain import review
  inspection=review(group,rows,threads)
 with (dest/(label+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 m=summarize(rows)
 if recovery:
  m.update(inspection)
  for key,flag in (("resumed",1),("missed",0)):
   cohort=[r for r in rows if r["resumed_120Hz"]==flag]
   if cohort:
    index=cohort[0]["id"]
    write(dest/(label+"-"+key+".npz"),group,index,index=index,actor=path,rise=str(recovery),supine=str(back))
 for name,idx in [('first',0),('shortest',int(np.argmin([r['metres']for r in rows]))),('longest',int(np.argmax([r['metres']for r in rows])))]:
  write(dest/(label+'-'+name+'.npz'),group,idx,index=idx,actor=path,rise=str(recovery),supine=str(back))
 print(label,m['success'],'walked',m['hit'],'hit',m['resumed'],'rose and walked',round(m['mean_metres'],3),'m',round(m['mean_steps'],2),'steps',round(m['median_drift_mm']or 0,2),'mm',flush=True)
 return m
def run(args):
 dest=ROOT/'evaluation'/args.label;dest.mkdir(parents=True,exist_ok=False)
 n=args.count
 values=dict(config=vars(args),geometry=HULL,models={},tests={})
 for k in ('actor','rise','supine'):
  src=vars(args)[k]
  if src and src!='hold':
   with np.load(src)as policy:
    values['models'][k]=dict(path=src,update=int(policy['update']),steps=int(policy['steps']),sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest())
 if not args.rise:
  actor=args.actor
  if args.silence:
   actor=load(args.actor)
   actor.wb[:]=0.
   # With no drive, a centered firing bin equals zero. Only motor biases remain.
  if args.ablate:
   actor=load(args.actor)
   if args.ablate=='relay':
    from nerve import rewire
    assert actor.topology=='measured'
    a=actor.dims[1];b=actor.dims[2]
    actor.wb,actor.shuffle=rewire(actor.wb,actor.sign[a:a+b],actor.swap_seed)
   elif args.ablate=='cadence':
    actor.p[0][1:3]=0.
   elif args.ablate=='feedback':
    actor.p[0][3:]=0.
  for effort in args.force:
   c,s,p,imp=inputs(n,SEED)
   b=simulate(actor,c,s,p,seconds=WALK_SECS,threads=args.threads,push={60:imp*effort},iteration=args.iteration,correction=args.correction)
   label='push-%02d'%effort
   values['tests'][label]=record(dest,label,b,n,args.actor,None,None)
   del b
 else:
  for label,direction in [('front',0),('back',180)]:
   c,s,p,imp=push_data(n,FALL_SEED,91,direction,16)
   def rollout(threads):
    return simulate(args.actor,c,s,p,seconds=RISE_SECS,threads=threads,push={60:imp},recovery=args.rise,
        back=args.supine,method=args.method,delay=args.delay,wait_blend=args.blend,stable=args.stable,
        back_method=args.back_method,iteration=args.iteration,correction=args.correction)
   b=rollout(args.threads)
   # Recompute every decision from one placement, preserving the inference
   # batch. The independent open-loop single-tick replay follows in record().
   from regain import compare
   check=compare(b,rollout(1),imp,args.delay,args.blend)
   values['tests'][label]=record(dest,label,b,n,args.actor,args.rise,args.supine,args.threads)
   values['tests'][label].update(check)
   del b
 (dest/'report.json').write_text(json.dumps(values,indent=2,default=float)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('label');p.add_argument('actor')
 p.add_argument('--rise');p.add_argument('--supine');p.add_argument('--method',default='center')
 p.add_argument('--delay',type=int,default=15);p.add_argument('--blend',type=float,default=.21)
 p.add_argument('--stable',type=int,default=12);p.add_argument('--threads',type=int,default=5)
 p.add_argument('--iteration',type=int,default=16);p.add_argument('--correction',type=int,default=5)
 p.add_argument('--back-method')
 p.add_argument('--count',type=int,default=N);p.add_argument('--silence',action='store_true')
 p.add_argument('--ablate',choices=['relay','cadence','feedback'])
 p.add_argument('--force',nargs='+',type=int,default=[0,18,32,65]);a=p.parse_args()
 assert not (a.ablate and a.silence)
 run(a)
