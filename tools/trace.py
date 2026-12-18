"""Diagnostic projected-link plot from raw physics records."""
from PIL import Image,ImageDraw
from pathlib import Path
import numpy as np,sys
from scipy.spatial.transform import Rotation as R
def plot(clip,label,times,columns=5,angle=14.,w=250,h=260):
 z=clip['state'];im=Image.new('RGB',(w*columns, h*((len(times)+columns-1)//columns)),(26,28,31))
 th=np.radians(angle);scale=min(.412,.82/(float(z[...,2].max())+.58))
 for j,t in enumerate(times):
  a=z[t];pt=a[:,:3];q=R.from_quat(a[:,3:7],scalar_first=True).as_matrix()
  base=np.exp(0)*pt[0]
  def pos(k,*v):return pt[k]+q[k]@np.array(v)
  def proj(v):
   u=v-base
   return (int(.5*w+(scale*h)*(-u[1]*np.cos(th)+u[0]*np.sin(th))),int(h*(.907-scale*v[2])))
  tile=Image.new('RGB',(w,h),(24,26,29));d=ImageDraw.Draw(tile)
  floor=proj((0,0,0))[1];d.line([(0,floor),(w,floor)],fill='#646467')
  d.text((8,7),str(t),fill='#ada8a5')
  def l(a,b,col,width=6):d.line([proj(a),proj(b)],col,width)
  def dot(a,r,col):
   x,y=proj(a);d.ellipse((x-r,y-r,x+r,y+r),fill=col)
  def leg(k,c):
   l(pt[k],pt[k+1],c,10);l(pt[k+1],pt[k+2],c,8)
   toe=pos(k+2,0,-.24,-.176);heel=pos(k+2,0,.075,-.176)
   l(pt[k+2],pos(k+2,0,0,-.176),c,8)
   l(toe,heel,'#48dac6' if a[k+2,13]>.5 else c,5);dot(pt[k+1],4,'#141414')
  def arm(k,c):
   l(pt[k],pt[k+1],c);l(pt[k+1],pos(k+1,0,0,-.363),c)
   dot(pos(k+1,0,0,-.363),6,'#f08a65' if a[k+1,13]>.5 else c);dot(pt[k+1],3,'#161616')
  leg(2,'#858492');arm(5,'#817e89')
  l(pt[0],pt[1],'#c9b6a0',15);l(pt[1],pos(1,0,0,.3),'#c8af91',21)
  l(pos(1,0,0,.26),pos(1,0,0,.47),'#918571',10)
  dot(pos(1,0,0,.476),13,'#f2ddbd');dot(pos(1,0,-.103,.484),3,'#1799a9')
  leg(7,'#e9d6b5');arm(10,'#ede8dd')
  if 'info' in clip:dot(clip['info'][t,:3],3,'#cc5049')
  im.paste(tile,(w*(j%columns),h*(j//columns)))
 im.save(label)
if __name__=='__main__':
 with np.load(sys.argv[1])as data:
  plot(data,sys.argv[2],list(map(int,sys.argv[3].split(','))),angle=float(sys.argv[4])if len(sys.argv)>4 else 14.)
