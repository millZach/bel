"""Narrow-phase hand and forearm clearance checks on fitted armor meshes.
Cached geometry is in rigid mount space. Re-evaluate transforms per sample.
The test checks for intersecting faces, not hydraulic pressures or joint fit.
"""
import numpy as np
from mathutils.bvhtree import BVHTree
from rig import U
class Reach:
 def __init__(self,a):
  self.parts=[];self.root=[];self.regions=[];self.names=[];self.box=[]
  roots=[]
  def zone(ob):
   while ob:
    k=ob.name
    if k in ('ElbowL','ElbowR','WristL','WristR'):return k
    if k in ('HipR','HipL','KneeR','KneeL','FootR','FootL','Pelvis','Thorax','Neck','Head'):return k
    if k.startswith(('Shoulder','Cardan','Disc')):return None
    ob=ob.parent
  for ob,*_ in a.plates:
   if ob.type!='MESH'or ob.hide_render:continue
   p=ob.parent;r=zone(p)
   if r is None:continue
   e=ob.evaluated_get(a.dg);mesh=e.to_mesh()
   if not len(mesh.polygons):
    e.to_mesh_clear();continue
   mesh.calc_loop_triangles()
   xyz=np.empty(3*len(mesh.vertices),'f');mesh.vertices.foreach_get('co',xyz)
   tri=np.empty(3*len(mesh.loop_triangles),'i');mesh.loop_triangles.foreach_get('vertices',tri)
   tr=np.array(p.matrix_world.inverted()@ob.matrix_world)
   vertices=xyz.reshape(-1,3)@tr[:3,:3].T+tr[:3,3]
   e.to_mesh_clear()
   if p not in roots:roots.append(p)
   self.root.append(roots.index(p));self.regions.append(r);self.names.append(ob.name)
   self.parts.append((vertices,tri.reshape(-1,3)))
   from itertools import product
   self.box.append(np.array(list(product(*zip(vertices.min(0),vertices.max(0))))))
  self.box=np.array(self.box);self.roots=roots
  isarm=np.array([k.startswith(('Wrist','Elbow'))for k in self.regions])
  self.hand=np.flatnonzero(isarm);self.body=np.flatnonzero(~isarm)
  assert len(self.hand)>20 and len(self.body)>30
  print('ARM CHECK',len(self.hand),len(self.body),'mesh plates',flush=True)
 def overlaps(self):
  mat=np.array([np.array(o.matrix_world)for o in self.roots])[self.root]
  xyz=self.box@mat[:,:3,:3].transpose(0,2,1)+mat[:,None,:3,3]
  lo=xyz.min(1);hi=xyz.max(1)
  u=self.hand;v=self.body
  hit=np.ones((len(u),len(v)),bool)
  for k in (0,2,1):
   hit&=hi[u,k,None]>=lo[v,k];hit&=lo[u,k,None]<=hi[v,k]
  def mesh(j):
   if j not in memo:
    x,tri=self.parts[j];vertices=x@mat[j,:3,:3].T+mat[j,:3,3]
    memo[j]=vertices.min(0),vertices.max(0),vertices,tri
   return memo[j]
  def bvh(j):
   if j not in trees:
    low,high,x,tri=mesh(j)
    trees[j]=BVHTree.FromPolygons(x.tolist(),tri.tolist(),all_triangles=True)
   return trees[j]
  memo={};trees={};pairs=[]
  for i,j in zip(*np.nonzero(hit)):
   left=u[i];right=v[j];a,b,_,_=mesh(left);c,d,_,_=mesh(right)
   if (a>d).any()or(c>b).any():continue
   result=bvh(left).overlap(bvh(right))
   if result:
    pairs.append([self.regions[left],self.regions[right],self.names[left],self.names[right],len(result)])
  return dict(arm_broad=int(hit.sum()),arm_intersections=len(pairs),arm_pairs=pairs)
