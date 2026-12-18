"""Build the visible course directly from the recording. Coordinates and
the incline at each seam come from the same rows passed to the collider.
The shader and line markings have no effect on the simulation."""
from rig import U
import numpy as np
class Deck:
 def __init__(self,studio):
  self.s=studio;self.objects={};self.active=None;self.mats={}
  self.receiver=next((ob.light_linking.receiver_collection for ob in studio.a.o if ob.name.startswith('Floor / broad rear')and ob.light_linking.receiver_collection),None)
 def palette(self):
  if self.mats:return
  for k,col,metal,rough in [
      ('Top',(.112,.109,.106),.24,.44),('Second',(.095,.094,.093),.27,.48),
      ('Riser',(.041,.04,.038),.15,.44),('Edge',(.50,.328,.19),.65,.34),
      ('Inlay',(.203,.19,.168),.42,.42)]:
   self.mats[k]=self.s.s['mat']('Course / '+k,col,metal,rough)
 def register(self,key,rows):
  self.palette();self.objects[key]=[]
  points=[];faces=[];colors=[]
  def quad(a,b,c,d,color):
   j=len(points);points.extend([tuple(q/U for q in p)for p in(a,b,c,d)])
   faces.append((j,j+1,j+2,j+3));colors.append(color)
  for j,(a,b,u,v) in enumerate(rows.astype(float)):
   if b-a<=.005:continue
   def height(s):return u+(v-u)*(s-a)/(b-a)
   def top(aa,bb,left,right,col,amount=.00022):
    quad((left,-aa,height(aa)+amount),(left,-bb,height(bb)+amount),
         (right,-bb,height(bb)+amount),(right,-aa,height(aa)+amount),col)
   w=7.5
   top(a,b,-w,w,'Second'if j%2 and b-a<.8 else 'Top',0.)
   # The riser exists only at a real discontinuity in the surface.
   if j:
    prev=float(rows[j-1,3])
    if abs(prev-u)>.00001:
     quad((-w,-a,prev),(-w,-a,u),(w,-a,u),(w,-a,prev),'Riser')
     if u>prev:top(a,min(a+.013,b),-1.025,1.025,'Edge')
   if j+1<len(rows) and rows[j+1,1]>rows[j+1,0] and v>rows[j+1,2]+.005:
    top(max(a,b-.013),b,-1.025,1.025,'Edge')
   for side in [-1.,1.]:
    x=side*1.025
    top(a,b,x-.0024,x+.0024,'Inlay',.00033)
    for e in range(int(np.ceil(a*5)),int(np.ceil(b*5))):
     dd=.2*e;s0=max(a,dd);s1=min(b,dd+(.009 if e%5==0 else .005))
     if s1-s0<.0001:continue
     left=side*(.91 if e%5==0 else .985)
     top(s0,s1,min(left,x),max(left,x),'Edge'if e%5==0 else 'Inlay',.00040)
  group=self.s.s['geometry']('Training floor / %02d'%len(self.objects),points,faces,self.mats['Top'],smooth=False)
  order=list(self.mats)
  for k in order[1:]:group.data.materials.append(self.mats[k])
  for poly,color in zip(group.data.polygons,colors):poly.material_index=order.index(color)
  if self.receiver and self.receiver.objects.get(group.name)is None:self.receiver.objects.link(group)
  self.objects[key].append(group)
 def use(self,rows):
  key=rows.tobytes()if rows is not None else None
  if self.active==key:return
  if self.active is not None:
   for ob in self.objects[self.active]:ob.hide_render=True
  if key is not None:
   if key not in self.objects:self.register(key,rows)
   for ob in self.objects[key]:ob.hide_render=False
  for ob in self.s.rulers:ob.hide_render=key is not None
  self.active=key
