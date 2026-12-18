"""Use verified v783 ID matches. Render a neuron's anchor, not its arbor."""
import numpy as np,csv,collections,hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
raw=base/'raw'
def build():
 ids=np.load(raw/'proofread_root_ids_783.npy',allow_pickle=False)
 ids=np.sort(ids.astype(np.int64))
 assert np.unique(ids).size==len(ids)==139255
 lookup={int(k):i for i,k in enumerate(ids)}
 n=len(ids)
 pos=np.full((n,3),np.nan,dtype='f');soma=pos.copy()
 classes=['']*n;flow=['']*n;nt=['']*n;names=['']*n;side=['']*n
 unknown=0;duplicate=0
 with (raw/'annotations.tsv').open(encoding='utf8') as fp:
  for a in csv.DictReader(fp,delimiter='\t'):
   k=int(a['root_id'])
   if k not in lookup:unknown+=1;continue
   i=lookup[k]
   if classes[i]:duplicate+=1;continue
   for v,key in ((pos,'pos'),(soma,'soma')):
    try:v[i]=[float(a[key+'_'+axis])for axis in 'xyz']
    except ValueError:pass
   nt[i]=a['top_nt'].lower();names[i]=a['cell_type'] or a['cell_class']
   side[i]=a['side'];classes[i]=a['super_class'];flow[i]=a['flow']
 # The upstream file describes positions in 4 x 4 x 40 nm voxels. Use micrometres.
 pos*=np.array([.004,.004,.040],dtype='f');soma*=np.array([.004,.004,.040],dtype='f')
 visible=np.isfinite(pos).all(1)
 sign=np.array([-1 if k in ('glutamate','gaba') else (1 if k=='acetylcholine' else 0) for k in nt],np.int8)
 report=dict(version='FAFB v783',proofread=len(ids),positioned=int(visible.sum()),somas=int(np.isfinite(soma).all(1).sum()),
   annotation_ids_outside_snapshot=unknown,duplicate_annotations=duplicate,superclass=dict(collections.Counter(classes)),transmitter=dict(collections.Counter(nt)),
   xyz_um=np.round(np.nanpercentile(pos,[0,.5,5,50,95,99.5,100],axis=0),2).tolist())
 np.savez_compressed(base/'anatomy.npz',ids=ids,point=pos,soma=soma,visible=visible,kind=classes,flow=flow,nt=nt,sign=sign,cell=names,side=side)
 (base/'anatomy.json').write_text(json.dumps(report,indent=2)+'\n')
 print('MAPPING',n,visible.sum(),unknown,duplicate)
 print('BOUNDS',np.array(report['xyz_um']).round(1))
 print('SUPERCLASS',report['superclass'])
if __name__=='__main__':build()
