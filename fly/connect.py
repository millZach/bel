"""Build reproducible three-layer routes from measured FlyWire v783 synapses.
Pair strength is summed across neuropils before applying the threshold.
Select routes for coverage using graph structure only, never a walking score.
"""
import numpy as np,json,hashlib,csv,sys,argparse
from pathlib import Path
from scipy import sparse
from anatomy import base,raw
def counts(minimum=5):
 import pyarrow as pa
 path=raw/'proofread_connections_783.feather'
 target=base/f'counts-{minimum}.npz'
 atlas=dict(np.load(base/'anatomy.npz'));ids=atlas['ids']
 info=json.loads((base/'sources.json').read_text())
 assert hashlib.md5(path.read_bytes()).hexdigest()=='f48f972d262323a102aed49af1396b8a'
 tags=atlas['kind'];ok=atlas['visible']&(atlas['sign']!=0)
 an=np.flatnonzero(np.isin(tags,['ascending','sensory_ascending'])&ok)
 center=np.flatnonzero((tags=='central')&ok)
 dn=np.flatnonzero((tags=='descending')&atlas['visible'])
 typ=np.zeros(len(ids),'i1')
 typ[an]=1;typ[center]=2;typ[dn]=3
 local=np.full(len(ids),-1,'i')
 for group in (an,center,dn):local[group]=np.arange(len(group))
 buffers=[[],[]];rows=total=dropped=0
 pa.set_cpu_count(1);pa.set_io_thread_count(1)
 with pa.memory_map(str(path),'r')as fp:
  src=pa.ipc.open_file(fp)
  for k in range(src.num_record_batches):
   batch=src.get_batch(k)
   def get(name):return batch.column(batch.schema.get_field_index(name)).to_numpy(zero_copy_only=False)
   pre,post,n=[get(s) for s in ('pre_pt_root_id','post_pt_root_id','syn_count')]
   rows+=len(n);total+=int(np.sum(n))
   i=np.minimum(np.searchsorted(ids,pre),len(ids)-1)
   j=np.minimum(np.searchsorted(ids,post),len(ids)-1)
   both=(ids[i]==pre)&(ids[j]==post)
   dropped+=int((~both).sum())
   for g,buf in enumerate(buffers):
    sel=both&(typ[i]==1+g)&(typ[j]==2+g)
    if sel.any():buf.append(np.stack((local[i[sel]],local[j[sel]],n[sel]),axis=1).astype('i'))
 info=dict(aggregate_rows=rows,reported_synapses=total,nonmember_rows=dropped,threshold=minimum)
 out=dict(an=an,relay=center,dn=dn)
 for name,buf,shape in zip(('a','b'),buffers,[(len(an),len(center)),(len(center),len(dn))]):
  i,j,n=np.vstack(buf).T
  grid=sparse.coo_matrix((n,(i,j)),shape=shape,dtype='i').tocsr()
  grid.sum_duplicates()
  grid.data[grid.data<minimum]=0;grid.eliminate_zeros()
  info[name]=dict(nonnegligible=grid.nnz,synapses=int(grid.sum()),shape=shape)
  t=grid.tocoo()
  out[name]=np.stack((t.row,t.col,t.data))
 np.savez_compressed(target,**out)
 (base/f'counts-{minimum}.json').write_text(json.dumps(info,indent=2,default=int)+'\n')
 print('AVAILABLE',info);return target
def construct(filename,stem='circuit',ni=128,nh=256,no=128,seed=617):
 # The two bracket matrices are sparse initially. A disjoint set of paths
 # makes it less likely that all motor channels depend on a handful of cells.
 data=np.load(filename);meta=dict(np.load(base/'anatomy.npz'))
 an,relay,dn=[data[k] for k in ['an','relay','dn']]
 def unpack(name,dim):
  i,j,n=data[name]
  return sparse.coo_matrix((n,(i,j)),shape=dim).tocsr()
 a=unpack('a',(len(an),len(relay))).T.tocsr()
 b=unpack('b',(len(relay),len(dn)))
 valid=np.flatnonzero((np.diff(a.indptr)>0)&(np.diff(b.indptr)>0))
 print('PATHS',len(valid),'possible central relay cells')
 rng=np.random.default_rng(seed)
 # Favor strong legs of a directed path, with diminishing returns for hubs.
 def score_matrix(m):
  p=m.astype(float);p.data=np.sqrt(p.data)
  n1=np.maximum(1,np.asarray(p.sum(0)).ravel())
  n2=np.maximum(1,np.asarray(p.sum(1)).ravel())
  q=sparse.diags(n2**(-.14))@p@sparse.diags(n1**(-.21))
  return q.tocsr()
 pa,pb=score_matrix(a),score_matrix(b)
 def best(m,k,n=5):
  u,v=m.indptr[k:k+2];ids=m.indices[u:v];w=m.data[u:v]
  idx=np.argsort(-w,kind='stable')[:n]
  return ids[idx],w[idx]
 paths=[]
 for j in valid:
  i,pi=best(pa,j);l,pl=best(pb,j)
  rel=1+.028*min(15,len(i)*len(l))
  for ia,sa in zip(i,pi):
   for ib,sb in zip(l,pl):
    paths.append((float(sa*sb*rel),int(ia),int(j),int(ib)))
 paths.sort(reverse=True)
 selected=[{}, {}, {}];dims=[ni,nh,no]
 for least in (3,2,1):
  for weight,i,j,k in paths:
   p=(i,j,k)
   if sum(idx not in v for idx,v in zip(p,selected))<least:continue
   if any(len(v)>=cap and idx not in v for idx,v,cap in zip(p,selected,dims)):continue
   for idx,v in zip(p,selected):v[idx]=1
  if all(len(v)==n for v,n in zip(selected,dims)):break
 # Fill remaining relay slots only when both measured endpoint populations connect.
 i,j,k=(np.asarray(list(v))for v in selected)
 avail=np.intersect1d(np.flatnonzero(a[:,i].getnnz(1)),np.flatnonzero(b[:,k].getnnz(1)))
 if len(j)<nh:
  options=np.setdiff1d(avail,j)
  w=np.asarray(pa[options][:,i].sum(1)).ravel()*np.asarray(pb[options][:,k].sum(1)).ravel()
  j=np.r_[j,options[np.argsort(-w)[:nh-len(j)]]]
 print('LAYERS',len(i),len(j),len(k))
 assert len(i)==ni and len(j)==nh and len(k)==no
 # Order by anatomical X for display and make the order independent of row iteration.
 i=i[np.argsort(meta['point'][an[i],0])];j=j[np.argsort(meta['point'][relay[j],0])];k=k[np.argsort(meta['point'][dn[k],0])]
 inp=an[i];mid=relay[j];out=dn[k]
 src=a[j][:,i].toarray().T.copy();dst=b[j][:,k].toarray().copy()
 assert np.all(src.max(0)>0) and np.all(src.max(1)>0) and np.all(dst.max(0)>0) and np.all(dst.max(1)>0)
 def weights(grid,ids):
  w=meta['sign'][ids,None]*np.sqrt(grid.astype('f'))
  # Symmetric degree adjustment and unit fan-in energy. Do not change signs.
  w/=np.maximum(1.,np.sqrt(np.sum(w*w,axis=1,keepdims=True)))**.30
  return (w/np.maximum(1.e-7,np.linalg.norm(w,axis=0,keepdims=True))).astype('f')
 wa,wb=weights(src,inp),weights(dst,mid)
 nodes=np.r_[inp,mid,out]
 q=dict(sizes=np.array([ni,nh,no],'i'),root=meta['ids'][nodes],index=nodes,point=meta['point'][nodes],
        kind=meta['kind'][nodes],side=meta['side'][nodes],cell=meta['cell'][nodes],nt=meta['nt'][nodes],sign=meta['sign'][nodes],
        contacts_a=src,contacts_b=dst,wa=wa,wb=wb,phase=rng.uniform(.05,.95,len(nodes)).astype('f'))
 np.savez_compressed(base/(stem+'.npz'),**q)
 def matrixinfo(w):
  return dict(shape=w.shape,edges=int(np.count_nonzero(w)),rank=int(np.linalg.matrix_rank(w)),negative=int((w<0).sum()))
 metrics=dict(counts=filename.name,seed=seed,layers=[ni,nh,no],nodes=len(nodes),pairs=int((src>0).sum()+(dst>0).sum()),
              synapses=int(src.sum()+dst.sum()),incoming=matrixinfo(wa),outgoing=matrixinfo(wb),product=matrixinfo(wa@wb),
              path_count=int(((src>0).astype(int)@(dst>0).astype(int)).sum()),
              identity_sha256=hashlib.sha256(q['root'].tobytes()+src.tobytes()+dst.tobytes()).hexdigest())
 (base/(stem+'.json')).write_text(json.dumps(metrics,indent=2)+'\n')
 with (base/(stem+'-nodes.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['layer','root_id','super_class','cell','side','predicted_transmitter','x_um','y_um','z_um'])
  for n,id in enumerate(nodes):
   w.writerow([('ascending' if n<ni else 'relay' if n<ni+nh else 'descending'),meta['ids'][id],meta['kind'][id],
     meta['cell'][id],meta['side'][id],meta['nt'][id],*np.round(meta['point'][id],4)])
 with (base/(stem+'-edges.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['pre_root_id','post_root_id','synapses','weight'])
  for frm,to,ns,t in ((inp,mid,src,wa),(mid,out,dst,wb)):
   for u,v in zip(*np.nonzero(ns)):w.writerow([meta['ids'][frm[u]],meta['ids'][to[v]],ns[u,v],t[u,v]])
 print('GRAPH',metrics)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--minimum',type=int,default=5);p.add_argument('--stem',default='circuit')
 p.add_argument('--shape',type=int,nargs=3,default=[128,256,128]);p.add_argument('--refresh',action='store_true')
 c=p.parse_args();file=base/f'counts-{c.minimum}.npz'
 if not file.exists() or c.refresh:file=counts(c.minimum)
 construct(file,c.stem,*c.shape)
