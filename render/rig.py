"""Apply a solved training take to the approved assembly without changing its file.
Use 'bash render/scene.sh fit render/rig.py checks/learn-best.npz 0 14 30'.
"""
import sys,os,math,json,time,hashlib
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector as V,Quaternion as Q,Matrix
U=.00185
X=V((1,0,0));Y=V((0,1,0));Z=V((0,0,1))
I=Q()
def rx(angle):return Q(X,math.radians(angle))
def ry(angle):return Q(Y,math.radians(angle))
def rz(angle):return Q(Z,math.radians(angle))
def qt(qa):
 q=Q(qa);q.normalize()
 if q.w<0:q.negate()
 return q
def drive_sample(z,mounts,grasp=.87,wrist=(11,-3,4)):
 world=[qt(row[3:7])for row in z]
 p={'Pelvis':V(z[0,:3])/U}
 q={'Pelvis':world[0],'Thorax':I,'Neck':I,'Head':I}
 rel=qt(world[0].inverted()@world[1])
 # The mechanical spine has five equally spaced bearings centered on the
 # simulator's single lumbar joint. Share the bend about that same center.
 for j,f in enumerate((.09,.20,.42,.20,.09)):q['Disc'+str(j)]=I.slerp(rel,f)
 for s,sf,k in [(-1,'R',2),(1,'L',7)]:
  q['Hip'+sf]=world[0].inverted()@world[k]
  q['Knee'+sf]=world[k].inverted()@world[k+1]
  # Both boots are independent world mounts in the film. They follow the
  # actual solved foot, including the few millimetres of constraint error.
  p['Foot'+sf]=V(z[k+2,:3])/U
  q['Foot'+sf]=world[k+2]
  q['Cardan'+sf]=world[1].inverted()@world[k+3]@rx(6)
  q['Shoulder'+sf]=rx(-6)
  q['Elbow'+sf]=world[k+3].inverted()@world[k+4]
  mount=wrist[sf] if isinstance(wrist,dict) else wrist
  q['Wrist'+sf]=rz(s*mount[0])@rx(mount[1])@ry(s*mount[2])
  p['Wrist'+sf]=V(mounts['Wrist'+sf]['p'])+Z*4.
 return ({k:tuple(qt(v)) for k,v in q.items()},{k:tuple(v)for k,v in p.items()},grasp)
class Actor:
 def __init__(self):
  import time
  self.api=api={'__name__':'first_light_robot','__file__':str(Path.cwd()/'stage.py')}
  exec(compile(bpy.data.texts['stage.py'].as_string(),'stage.py','exec'),api)
  api['frame'](592)
  self.set=api['second'];self.set['set_endset']()
  self.scene=bpy.context.scene;self.o=api['ob'];self.plates=self.set['movers']
  self.parts=list(self.o)
  self.mounts=json.loads(Path('model/rig.json').read_text())['mounts']
  self.rams=[a for a in self.parts if 'pair' in a]
  self.tubes=[a for a in self.parts if 'route' in a]
  self.links={a:[(self.o[k],V(co))for k,co in (json.loads(a['route'])[0],json.loads(a['route'])[-1])]for a in self.tubes}
  self.fingers={a:a.rotation_quaternion.copy()for a in self.parts if len(a.name)==4 and a.name[0] in 'RL' and a.name[1] in '01234' and a.name[2]=='.'}
  self.scales={a:a.scale.copy()for r in self.rams for a in (r,self.o[r['pair']])}
  assert len(self.rams)==18 and len(self.tubes)==48 and len(self.plates)==992
  assert 'Braid.020' not in self.o and 'Braid.029' not in self.o
  self.sample=None;self.dg=bpy.context.evaluated_depsgraph_get()
  self.shell=None
 def pose(self,z,grasp=.87,adjust=True,wrist=(11,-3,4)):
  # The old draw call blended the grip from an animated hand. Start from
  # the fully fitted hand for every evaluation so out-of-order seeks agree.
  for a,q in self.fingers.items():a.rotation_quaternion=q
  for a,b in self.scales.items():a.scale=b
  self.sample=sample=drive_sample(z,self.mounts,grasp,wrist)
  self.set['samples7']=[sample]*437
  self.set['drive7'](641.)
  self.set['flex_armor7'](641.)
  bpy.context.view_layer.update()
  if adjust:self.fit_cylinders()
  return sample
 def fit_cylinders(self):
  # Split a short or extended cylinder's travel over both sliding sleeves.
  # Only their local lengths may change. Both clevises stay on the mount.
  for a in self.rams:
   b=self.o[a['pair']];s=a['case'];r=a['bore']
   d=(a.matrix_world.translation-b.matrix_world.translation).length
   la=(a.matrix_world.to_3x3()@Z).length*s
   lb=(b.matrix_world.to_3x3()@Z).length*s
   if d-la<r*2.+.7:
    limited=max(1.,d-r*2.-.7)
    a.scale.z*=limited/la;la=limited
   if la+.945*lb-d<1.6:
    b.scale.z*=(d+1.6-la)/(.945*lb)
  bpy.context.view_layer.update()
 def mounts_world(self):
  return np.array([np.asarray(self.o[k].matrix_world) for k in self.sample[0]])
 def collect(self):
  # Cache the fitted surfaces in local plate-parent coordinates. Evaluate
  # each mesh once at the fixed grip. This is only used for measurements.
  cloud={}
  for a,*_ in self.plates:
   if a.type!='MESH' or a.hide_render:continue
   root=a.parent
   if root is None:continue
   e=a.evaluated_get(self.dg);m=e.to_mesh()
   data=np.empty(len(m.vertices)*3,'f');m.vertices.foreach_get('co',data)
   tr=np.array(root.matrix_world.inverted()@a.matrix_world)
   points=data.reshape(-1,3)@tr[:3,:3].T+tr[:3,3]
   if len(points):cloud.setdefault(root,[]).append(points)
   e.to_mesh_clear()
  self.shell={k:np.vstack(v).astype('f')for k,v in cloud.items()}
  self.hands={'R':[],'L':[]}
  for mount in self.shell:
   p=mount
   while p:
    if p.name in ('WristR','WristL'):
     self.hands[p.name[-1]].append(mount.name);break
    p=p.parent
 def measurements(self,z,complete=True):
  if self.shell is None:self.collect()
  lower={}
  for ob,v in self.shell.items():
   tr=np.array(ob.matrix_world[2],'f')
   lower[ob.name]=float(((v@tr[:3]).min()+tr[3])*U)
  low=min(lower,key=lower.get)
  rams=[];bad=[];end_error=[];slack=[];angles=[]
  for a in self.rams:
   b=self.o[a['pair']];d=b.matrix_world.translation-a.matrix_world.translation
   wa=a.matrix_world.to_3x3()@Z;wb=b.matrix_world.to_3x3()@Z
   rams.append(((wa.length+.945*wb.length)*a['case']-d.length,d.length-wa.length*a['case']-2*a['bore'],
      max(wa.normalized().cross(d).length,wb.normalized().cross(d).length),a.name,float(a.scale.z),float(b.scale.z)))
  for a,pairs in self.links.items():
   ss=a.data.splines[0]
   for j in [0,-1]:
    mount,x=pairs[j];end_error.append((a.matrix_world@ss.bezier_points[j].co-mount.matrix_world@x).length)
   if 'free_length' in a:slack.append(abs(ss.calc_length()-a['free_length']))
  ankle=max(((self.o['Knee'+s].matrix_world@(-Z*256))-self.o['Foot'+s].matrix_world.translation).length*U for s in 'RL')
  if complete:
   for a,_,_,_,_,p,q in self.plates:
    if a.hide_render or (a.location-p).length>.0001 or abs(abs(a.rotation_quaternion.dot(q))-1)>.00001:bad.append(a.name)
  pivots='Pelvis Disc2 HipR KneeR FootR ShoulderR ElbowR HipL KneeL FootL ShoulderL ElbowL'.split()
  err=[(self.o[k].matrix_world.translation*U-V(x[:3])).length for k,x in zip(pivots,z)]
  for k,x in zip(pivots,z):
   if k=='Disc2':k='Thorax'
   angles.append(abs(self.o[k].matrix_world.to_quaternion().dot(qt(x[3:7]))))
  glove={side:min((lower[k]for k in self.hands[side]),default=10.)for side in 'RL'}
  return dict(gloveR=round(glove['R'],6),gloveL=round(glove['L'],6),minpart=low,floor=round(lower[low],6),soleR=round(lower['FootR'],6),soleL=round(lower['FootL'],6),
   pivot=max(err),angle=1-min(angles),ankle=ankle,detached=len(bad),tube_end=max(end_error)*U,slack=max(slack)*U,
   reach=min(x[0] for x in rams)*U,clearance=min(x[1] for x in rams)*U,axis=max(x[2]for x in rams)*U,
   min_scale=min(r[4] for r in rams),max_scale=max(r[5] for r in rams))
def inspect():
 a=Actor();args=sys.argv[sys.argv.index('--')+1:]
 state=np.load(args[0])['state'];frames=[int(s)for s in args[1:]]
 print('TALLY',len(a.plates),len(a.fingers),len(a.parts),len(a.tubes),len(a.rams),len(state))
 print('SET',a.set['veil'].name)
 print('PAD',[o.name for o in a.o if o.name.startswith('Pad /')])
 print('LIGHTS',sum(o.type=='LIGHT' and not o.hide_render for o in a.o))
 print('AREAS',[(o.name,o.parent.name if o.parent else '-') for o in a.o if o.type=='LIGHT' and not o.hide_render][:16])
 print('STAGE',[(o.name,o.type) for o in a.o if o.name.startswith(('Jump /','Floor /'))])
 print('SCREEN',a.scene.camera.name,a.scene.camera.data.sensor_fit,tuple(a.scene.camera.location),a.scene.camera.data.lens)
 print('HIDDEN',[(k,a.set['groups'][k].hide_render)for k in ('Orbit','Sky','Chamber','Beams','Gas')])
 start=time.monotonic();r=[]
 for i in frames+[frames[0]]:
  a.pose(state[i]);m=a.measurements(state[i]);r.append(a.mounts_world())
  print('ACTOR',i,{k:round(float(v)*1000,4)if isinstance(v,(float,np.floating)) and k not in ('max_scale','min_scale')else v for k,v in m.items()})
 assert np.allclose(r[0],r[-1],atol=.0001)
 print('SEEK',abs(r[0]-r[-1]).max(),'TIME',time.monotonic()-start)
def hand_cloud(path,frame,out):
 # Cache the actual glove surfaces at a neutral wrist. A no-load, fitted
 # hand has no extra physics axes. Select its mount once for a trial.
 a=Actor();z=np.load(path)['state'][frame]
 rows={}
 for idx,g in enumerate((0.,.04,.10,.16,.21,.28,.35,.43,.55)):
  a.pose(z,g,wrist=(0.,0.,0.))
  if a.shell is None:a.collect()
  for side in 'RL':
   joint=a.o['Wrist'+side];tr=joint.matrix_world.copy()
   rows[side]=np.array(tr)
   for j in range(6):
    group=[]
    for ob,v in a.shell.items():
     if ob.name not in a.hands[side]:continue
     pick=(ob.name.startswith(side+str(j)+'.') if j<5 else not ob.name.startswith(tuple(side+str(k)+'.' for k in range(5))))
     if pick:
      mat=np.array(tr.inverted()@ob.matrix_world)
      group.append(v@mat[:3,:3].T+mat[:3,3])
    rows[side+str(idx)+'_'+str(j)]=np.vstack(group)
  rows['g'+str(idx)]=g
 np.savez_compressed(out,**rows)
 print('GLOVE CLOUD',path,frame,out)
def support_test(path,frame=21):
 from contact import Reach
 a=Actor();z=np.load(path)['state'][frame]
 a.pose(z);a.collect();print('HAND ROOTS',a.hands,flush=True)
 clearance=Reach(a)
 for grasp in (.87,.53,.22,.03):
  for wrist in ((11,-3,-9),(11,-3,4),(0,15,0),(0,-22,0),(0,-50,0),(0,50,0),
                (68,0,0),(-68,0,0),(0,0,42),(0,0,-42),(62,-46,0),(-62,38,0)):
   a.pose(z,grasp,wrist=wrist)
   r=a.measurements(z);contact=clearance.overlaps()
   print('HAND TEST',grasp,wrist,int(1000*r['gloveR']),int(1000*r['gloveL']),
         r['minpart'],r['soleR'],r['soleL'],contact['arm_intersections'],flush=True)
if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:]
 if args[0]=='--hand-cloud':hand_cloud(args[1],int(args[2]),args[3])
 elif args[0]=='--support':
  sys.path.insert(0,str(Path('render').resolve()))
  support_test(args[1],int(args[2]))
 else:inspect()
