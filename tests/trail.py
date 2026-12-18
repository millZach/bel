from hike import *
from replay import repeat
from rollout import episode,write
import csv,argparse,json
def check(path,name,n,seed,difficulty,probes,seconds,threads,routes):
 folder=Path('evaluation')/name;folder.mkdir(parents=True,exist_ok=False)
 result=dict(actor=path,count=n,seed=seed,scale=difficulty,probes=probes,seconds=seconds,courses={})
 for k in routes:
  b=run(path,k,n,seed,difficulty,seconds,threads=threads,feedback=probes)
  rows=[dict(id=i,**report(episode(b,i)))for i in range(n)]
  with (folder/(k+'.csv')).open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  out={field:float(np.mean([r[field] for r in rows])) for field in rows[0]if field!='id'}
  for field in ('standing','success','hit'):out[field]=int(sum(r[field]for r in rows))
  print(k,out['success'],'passed',out['standing'],'standing',round(out['metres'],2),'m',round(out['steps'],1),'steps',round(out['highest_ground_m'],2),'high',flush=True)
  for title,idx in [('first',0),('top',int(np.argmax([r['score']for r in rows]))),('low',int(np.argmin([r['score']for r in rows])))]:
   q=episode(b,idx);z=repeat(q,True)
   write(folder/(k+'-'+title+'.npz'),b,idx,slot=idx,model=path,scale=difficulty,probes=probes,course=k)
  result['courses'][k]=out
 (folder/'report.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('name');p.add_argument('--n',type=int,default=48)
 p.add_argument('--seed',type=int,default=720983);p.add_argument('--difficulty',type=float,default=1.);p.add_argument('--probes',action='store_true')
 p.add_argument('--seconds',type=float,default=16.);p.add_argument('--threads',type=int,default=5);p.add_argument('--routes',nargs='+',default=terrain.NAMES)
 check(**vars(p.parse_args()))
