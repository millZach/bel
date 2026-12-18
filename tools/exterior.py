"""Compile a more detailed collision hull for independent transfer trials.
Sample the approved shell in its mount coordinates. Use direct support points
and pad them by 2.5 mm. No body-state adjustment or replay warp is involved.
"""
from pathlib import Path
import numpy as np,json
def hull(data,name,limit=153):
 from scipy.spatial import ConvexHull
 mid=np.zeros(3);mid[1:]=np.mean(data,axis=0)[1:]
 h=ConvexHull(data);v=data[h.vertices]
 k=np.arange(694);z=1.-2.*(k+.5)/len(k);t=k*2.399963229728653
 radius=np.sqrt(1.-z*z)
 dirs=np.r_[np.stack((radius*np.cos(t),radius*np.sin(t),z),1),np.eye(3),-np.eye(3)]
 # Keep every support within one millimetre of the full hull where possible.
 dot=v@dirs.T;whole=dot.max(0);chosen=[]
 err=np.full(len(whole),np.inf);peak=np.full(len(whole),-np.inf)
 while len(chosen)<limit and np.max(err)>.00085:
  i=np.argmax(err);j=int(np.argmax(dot[:,i]))
  assert j not in chosen
  chosen.append(j);peak=np.maximum(peak,dot[j]);err=whole-peak
 pts=v[chosen].copy()
 pts+=.0025*(pts-mid)/np.linalg.norm(pts-mid,axis=1)[:,None]
 print(name,len(pts),'sample max error',round(err.max()*1000,2),'mm')
 lines=['inline ShapeRef make'+name+'(){',' const Vec3 p[]={']
 lines+=['  Vec3('+','.join(f'{f:.8f}f' for f in p)+'),'for p in pts]
 lines+=[' };',' ConvexHullShapeSettings opt(p,sizeof(p)/sizeof(p[0]),.0032f);',
 ' opt.mHullTolerance=.00032f;auto result=opt.Create();',
 ' if(result.HasError()){fprintf(stderr,"%s",result.GetError().c_str());std::abort();}',
 ' return result.Get();','}']
 return '\n'.join(lines)
if __name__=='__main__':
 x=np.load('model/surfaces.npz')
 mounts=json.loads(Path('model/rig.json').read_text())['mounts']
 header=['// Generated from measured fitted surfaces with tools/exterior.py.']
 for name in ['Head','Thorax']:
  data=x[name]*np.array(mounts[name]['scale'])*.00185
  z=(336 if name=='Head' else 208)*.00185-.145
  data[:,2]+=z
  # Lower skirt overlaps the pelvis and is covered by its own collision shape.
  if name=='Thorax':data=data[data[:,2]>-.047]
  header.append(hull(data,name))
 Path('src/outer.hpp').write_text('\n'.join(header)+'\n')
