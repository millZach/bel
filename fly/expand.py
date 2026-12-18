"""Double the total cell count, retaining the terminals, trainable size and shared cell phases."""
import numpy as np,json
from connect import base,construct
def main():
 small=dict(np.load(base/'circuit.npz'))
 construct(base/'counts-5.npz','wider',128,768,128)
 file=base/'wider.npz';big=dict(np.load(file))
 a,i,j=np.intersect1d(small['root'],big['root'],return_indices=True)
 assert len(a)==512 and len(np.unique(big['root']))==1024
 assert all(np.array_equal(small['root'][q],big['root'][q])for q in (slice(128),slice(-128,None)))
 extra=np.setdiff1d(np.arange(1024),j)
 phases=big['phase'].copy()
 phases[j]=small['phase'][i]
 phases[extra]=big['phase'][512:]
 big['phase']=phases
 assert np.array_equal(big['phase'][j],small['phase'][i])
 for key in ('a','b'):
  tag='contacts_'+key
  ni,nj=np.intersect1d(small['root'][128:-128],big['root'][128:-128],return_indices=True)[1:]
  if key=='a':assert np.array_equal(small[tag][:,ni],big[tag][:,nj])
  else:assert np.array_equal(small[tag][ni,:],big[tag][nj,:])
 np.savez_compressed(file,**big)
 m=json.loads(file.with_suffix('.json').read_text());m['shared_cells']=len(a)
 m['shared_phase']=True;m['same_input_output']=True
 file.with_suffix('.json').write_text(json.dumps(m,indent=2)+'\n')
 print('RETAINED',len(a),'cell identities, initial phases and contact counts')
if __name__=='__main__':main()
