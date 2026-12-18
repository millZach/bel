"""Measure fitted armor in the frame of each mechanical joint. No scene writes."""
from pathlib import Path
import bpy, numpy as np, json
exec(bpy.data.texts['stage.py'].as_string())
frame(592)
dg=bpy.context.evaluated_depsgraph_get()
obs={}
def measure_walking():
 for a,*_ in second['movers']:
  if a.type!='MESH' or a.hide_render: continue
  root=a.parent
  if root is None:continue
  while root.parent is not None and root.name[0] in 'RL' and root.name[1:2] in '01234':
   root=root.parent
  b=a.evaluated_get(dg);m=b.to_mesh()
  v=np.empty(len(m.vertices)*3,'f');m.vertices.foreach_get('co',v)
  tr=np.array(root.matrix_world.inverted()@a.matrix_world)
  pts=v.reshape(-1,3)@tr[:3,:3].T+tr[:3,3]
  if len(pts):obs.setdefault(root.name,[]).append(pts)
  b.to_mesh_clear()
 for k,buf in obs.items():
  pts=np.vstack(buf);obs[k]=pts.astype('f')
  if not k.endswith('R'):print('MEASURE',k,*[np.round(a,1)for a in (pts.min(0),pts.max(0))])
  if k=='FootL':
   for z in (-103,-96,-80,-50,-23,5):
    w=pts[pts[:,2]<z]
    print('BOOT',z,w.min(0).round(2),w.max(0).round(2))
 np.savez_compressed('model/surfaces.npz',**obs)
 print('BODY',len(obs))
measure_walking()
