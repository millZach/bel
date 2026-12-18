"""Adapt the existing photographic cove for horizontal tracking shots.
The recorded body and the measuring marks stay in fixed, metric world space.
Only the camera, lights and distant backdrop follow the action.
"""
import sys,math,numpy as np,bpy
from pathlib import Path
from mathutils import Vector as V,Matrix
from rig import U,X,Y,Z,rz
class Studio:
 def __init__(self,a,marks=True,long_course=False):
  self.a=a;self.s=a.set;self.scene=a.scene;self.cam=self.scene.camera
  self.wall=self.s['veil'];self.wall_home=self.wall.matrix_world.copy()
  self.rx=[];self.ry=[];self.shift=[]
  for ob in a.o:
   if ob.name.startswith('Pad / '):ob.hide_render=True
  nt=self.wall.active_material.node_tree
  # Move the far-wall pools and floor-light falloff with the camera. The
  # procedural grain itself continues to sample the world's XYZ position.
  for node in list(nt.nodes):
   if node.type!='VECT_MATH' or node.operation!='DOT_PRODUCT':continue
   v=V(node.inputs[1].default_value)
   if abs(v.z)>.8:continue
   source=node.inputs[0].links[0].from_socket
   off=nt.nodes.new('ShaderNodeVectorMath');off.operation='SUBTRACT'
   nt.links.new(source,off.inputs[0]);nt.links.new(off.outputs[0],node.inputs[0])
   self.shift.append(off.inputs[1])
   if v.x>.8:self.rx.append(node.inputs[1])
   elif v.y>.8:self.ry.append(node.inputs[1])
  self.s['offset_x'].default_value=0.;self.s['scale_x'].default_value=1.
  self.s['floor_frost'].default_value=.99
  self.s['wall_transition'].default_value=1.
  finish=nt.nodes['Principled BSDF']
  rr=finish.inputs['Roughness'];source=rr.links[0].from_socket
  matte=nt.nodes.new('ShaderNodeMath');matte.operation='MAXIMUM'
  nt.links.new(source,matte.inputs[0]);matte.inputs[1].default_value=.405
  nt.links.new(matte.outputs[0],rr)
  for a0,e in self.s['edge_returns']:a0.data.energy=e*1.20
  for name,loc,aim,size,power,tint in [
    ('Track / high silk',(-315,-550,1126),(0,0,560),(412,991),3.45,(1.,.952,.91)),
    ('Track / narrow return',(701,307,766),(0,0,445),(107,1182),7.4,(.856,.936,1.)),
    ('Track / wrap',(-535,470,820),(0,0,514),(342,1086),6.85,(.963,.937,.92)),
    ('Track / board',(533,-358,388),(0,0,244),(253,964),3.64,(.83,.913,1.)),
    ('Track / lower edge',(-221,591,495),(0,0,214),(1312,129),7.14,(.843,.924,1.)),
    ('Track / soft floor',(-792,24,282),(0,0,304),(299,758),4.15,(1.,.953,.909))]:
   ob=self.s['rect'](name,loc,aim,size,power,tint)
   ob.light_linking.receiver_collection=self.s['groups']['plates']
  bpy.context.view_layer.update()
  self.lights=[(ob,ob.matrix_world.copy(),ob.name.startswith('Floor /'))for ob in a.o if ob.type=='LIGHT' and not ob.parent]
  self.cam.data.dof.use_dof=False
  self.cam.data.sensor_width=36.;self.cam.data.sensor_fit='HORIZONTAL'
  self.cam.data.clip_start=1.;self.cam.data.clip_end=35000.
  self.rulers=[]
  if marks:self.inlay(long_course)
  from course_stage import Deck
  self.deck=Deck(self)
  print('STUDIO',len(self.lights),'lamps',len(self.rx),len(self.ry),len(self.shift),'coordinates')
 def inlay(self,long_course=False):
  # Thin inlaid ticks every 20 cm, with wider marks at each metre.
  s=self.s
  def assemble(name,tone,metal,rough,selector):
   points=[];faces=[]
   def bar(x,y,w,d):
    i=len(points)
    points.extend([((x+w*u)/U,(y+d*v)/U,.065) for u,v in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])
    faces.append((i,i+1,i+2,i+3))
   selector(bar)
   material=s['mat'](name,tone,metal,rough)
   obj=s['geometry'](name,points,faces,material,smooth=False)
   obj.visible_shadow=False
   stage=next((ob for ob in self.a.o if ob.name.startswith('Floor / broad rear')),None)
   if stage and stage.light_linking.receiver_collection:
    stage.light_linking.receiver_collection.objects.link(obj)
   self.rulers.append(obj)
   return obj
  def rail(bar):
   for side in (-1,1):
    bar(.879*side,-51.5 if long_course else -4.5,.003,111 if long_course else 17)
    for j in range(-20,536 if long_course else 66):
     if j%5:bar(.862*side,-.2*j,.031,.005)
  def brass(bar):
   for side in (-1,1):
    for j in range(-4,108 if long_course else 14):
     bar(.822*side,-j,.115,.009)
     if j==0:bar(.822*side,.019,.115,.004)
  assemble('Track / scale',(.123,.12,.11),.34,.47,rail)
  assemble('Track / metres',(.46,.395,.277),.58,.33,brass)
 def view(self,focus,yaw=58.,height=2.19,distance=6.,elevation=5.,aspect=16/9,anchor=None):
  target=V(focus)/U;ref=V(anchor)/U if anchor is not None else target.copy();ref.z=0
  turn=rz(-yaw);direction=turn@Y;horizontal=turn@X
  rad=math.radians(elevation)
  location=target+distance/U*(-math.cos(rad)*direction+math.sin(rad)*Z)
  cam=self.cam;cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.
  cam.data.shift_x=cam.data.shift_y=0.
  cam.data.lens=36.*distance/(height*aspect)
  cam.matrix_world=Matrix.Translation(location)@(target-location).to_track_quat('-Z','Y').to_matrix().to_4x4()
  cam.data.dof.focus_distance=distance/U
  delta=23.25-yaw
  translate=Matrix.Translation(ref)
  track=translate@rz(delta).to_matrix().to_4x4()
  light=translate@rz(.43*delta).to_matrix().to_4x4()
  self.wall.matrix_world=track@self.wall_home
  if self.deck.active is not None:self.wall.location.z-=.125/U
  for a,m,stage in self.lights:a.matrix_world=(track if stage else light)@m
  for plug in self.shift:plug.default_value=ref
  for plug in self.rx:plug.default_value=horizontal
  for plug in self.ry:plug.default_value=direction
  bpy.context.view_layer.update()
 def markers(self,aspect):
  c=self.cam;inv=c.matrix_world.inverted()
  markers={}
  for name in ['HipR','KneeR','FootR','HipL','KneeL','FootL','Pelvis','Disc2']:
   p=inv@self.a.o[name].matrix_world.translation
   k=(c.data.lens/36.)/(-p.z)
   markers[name]=[round(.5+k*p.x,7),round(.5-k*p.y*aspect,7)]
  return markers
 def limits(self,aspect=16/9):
  c=self.cam;inv=c.matrix_world.inverted()
  mats=np.asarray([inv@obj.matrix_world for obj,*_ in self.a.plates])
  bb=np.asarray([obj.bound_box[:] for obj,*_ in self.a.plates])
  p=bb@mats[:,:3,:3].transpose(0,2,1)+mats[:,None,:3,3]
  xy=p[:,:,:2]/(-p[:,:,2:])*(c.data.lens/36.)*np.array([1.,aspect])
  flat=xy.reshape(-1,2)+.5
  return np.r_[flat.min(0),1.-flat.max(0)]
