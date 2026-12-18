"""Reconstruct a previous seeded training run, with six nonintrusive cameras.
Require exact equality of saved weights and optimizer tensors, validation and
training measurements. Elapsed seconds and throughput are naturally excluded.
"""
from pathlib import Path
import numpy as np
import subprocess,sys,json,os,hashlib,csv
root=Path(__file__).resolve().parents[1]
def check(one,two):
 def cmp_csv(s,omit):
  a,b=[list(csv.DictReader((d/s).open()))for d in (one,two)]
  assert len(a)==len(b)
  for i,(x,y) in enumerate(zip(a,b)):
   for k in x:
    if k not in omit:assert x[k]==y[k],(i,k,x[k],y[k])
  return len(a)
 n=cmp_csv('history.csv',('seconds','sps'))
 val=cmp_csv('validation.csv',('seconds',))
 models=0;tensors=0
 for path in sorted(one.glob('*.npz')):
  with np.load(path) as a,np.load(two/path.name) as b:
   assert set(a.files)==set(b.files)
   for k in a:
    assert np.array_equal(a[k],b[k]),(path.name,k)
    tensors+=1
   models+=1
 report=dict(original=one.name,reconstruction=two.name,training_rows=n,validation_rows=val,checkpoints=models,tensors=tensors,
             result='All training and validation fields other than wall clock and throughput, and all checkpoint arrays, exactly equal')
 (two/'matched.json').write_text(json.dumps(report,indent=2)+'\n')
 print(report)
if __name__=='__main__':
 name=sys.argv[1];src=root/'runs'/name;dst=root/'runs'/sys.argv[2]
 if '--verify' not in sys.argv:
  cfg=json.loads((src/'config.json').read_text())
  script={'walk01':'train','rise01':'rise'}[name]
  # Build the exact archived simulation for this run. Walking pre-dated
  # the later addition of initial height offsets for floor experiments.
  import shutil
  working=root/'build'/('seed-'+name)
  working.mkdir(parents=True,exist_ok=True)
  code=working/'src';code.mkdir(exist_ok=True)
  for f in (src/'source').glob('*'):
   if f.name=='build.sh':shutil.copy2(f,working/f.name)
   else:shutil.copy2(f,code/f.name)
  shutil.copy2(root/'src/record.py',code/'record.py')
  for k in ['local','runs']:
   p=working/k
   if not p.is_symlink():p.symlink_to(root/k,target_is_directory=True)
   assert p.resolve()==(root/k).resolve()
  env={**os.environ,'PYTHONPATH':str(code)}
  subprocess.run(['bash','build.sh'],cwd=working,env=env,check=True)
  cmd=[sys.executable,'-Bu','src/record.py',script,dst.name]
  for k,v in cfg.items():
   if v is not None and k!='run':cmd+=['--'+k,str(v)]
  print('Reconstructing',name,*cmd,flush=True);subprocess.run(cmd,cwd=working,env=env,check=True)
 check(src,dst)
