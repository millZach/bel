"""Editorial type and drawing helpers. All lettering belongs to exported films."""
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import numpy as np,math
INK=(8,10,14);BONE=(244,241,231);MIST=(163,176,184);TEAL=(103,237,219);GOLD=(255,173,98);BLUE=(178,202,245)
@lru_cache(maxsize=52)
def font(px,weight=500,mono=False):
 if mono:return ImageFont.truetype('/usr/share/fonts/Adwaita/AdwaitaMono-'+('Regular' if weight<600 else 'Bold')+'.ttf',px)
 f=ImageFont.truetype('/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf',px)
 axes=f.get_variation_axes()
 if axes:f.set_variation_by_axes([weight if a['name']==b'Weight' else a['default'] for a in axes])
 return f
def write(d,xy,s,px,col=BONE,weight=500,mono=False,anchor='ls'):
 d.text(tuple(map(round,xy)),str(s),font=font(px,weight,mono),fill=col,anchor=anchor)
def caps(d,xy,s,px=17,col=TEAL,space=2.,weight=600):
 x,y=xy;f=font(px,weight,True)
 for c in s:
  d.text((round(x),round(y)),c,font=f,fill=col,anchor='ls')
  x+=f.getlength(c)+space
def bar(d,xy,col):
 x,y,w=xy;d.line(((x,y),(x+w,y)),fill=col,width=1)
def disc(d,xy,r,col):
 x,y=xy;d.ellipse((x-r,y-r,x+r,y+r),fill=col)
def easing(x):
 x=min(1.,max(0.,x));return x*x*(3-2*x)
def blend(img,layer,f):
 if f>=1:return layer
 if f<=0:return img
 return Image.blend(img,layer,float(f))
def chart(d,x,y,w,h,series,limits,col,width=3):
 values=np.asarray(series);n=len(values)
 if n<2:return
 j=np.maximum(0.,np.minimum(1.,(values-limits[0])/(limits[1]-limits[0])))
 pts=list(zip(np.linspace(x,x+w,n),y+h*(1.-j)))
 d.line(pts,col,width=width,joint='curve')
 return pts[-1]
