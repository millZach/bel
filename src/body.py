"""Thin NumPy bridge to independent Jolt worlds. Angles are radians, distances metres."""
from pathlib import Path
import ctypes as C
import os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
HULL='cast' if os.getenv('FL_CAST')=='1' else ('arena' if os.getenv('FL_TRACK')=='1' else 'landing') if os.getenv('FL_LAND')=='1' else 'grip' if os.getenv('FL_GRIP')=='1' else 'course' if os.getenv('FL_TRACK')=='1' else 'outer' if os.getenv('FL_ARMOR')=='1' else 'stride'
lib=C.CDLL(str(ROOT/'build'/('lib'+HULL+'.so')))
ptr=C.c_void_p
lib.create_batch.argtypes=[C.c_int]*4
lib.create_batch.restype=ptr
lib.free_batch.argtypes=[ptr];lib.free_batch.restype=None
lib.actuator_table.argtypes=[ptr];lib.actuator_table.restype=None
lib.reset_batch.argtypes=[ptr]*5;lib.reset_batch.restype=None
lib.advance_batch.argtypes=[ptr,ptr,ptr,C.c_float,C.c_int,ptr]
lib.advance_batch.restype=C.c_int
if HULL in ('course','arena'):
 lib.assign_terrain.argtypes=[ptr]*3;lib.assign_terrain.restype=None
if HULL=='grip':
 lib.set_floor_friction.argtypes=[ptr,ptr];lib.set_floor_friction.restype=None
PARTS='pelvis torso thighR shinR bootR armR foreR thighL shinL bootL armL foreL'.split()
NAMES=['spine pitch','spine roll','spine yaw']+[s+' '+k for s in ('R','L') for k in ('hip pitch','hip roll','hip yaw','knee','ankle pitch','ankle roll','shoulder pitch','shoulder roll','elbow')]
NB=12;NA=21;NF=24
MASS=np.array([12,32]+[9,5.1,3.8,3.6,3.1]*2,np.float32)
SPEC=np.zeros((NA,5),np.float32);lib.actuator_table(SPEC.ctypes.data)
LO,HI,KP,KD,TORQUE=SPEC.T
CFG_KEYS='friction strength gravity pitch roll yaw height vx vy vz wx wy wz weight'.split()
def config(n=1,**kw):
 out=np.zeros((n,14),np.float32)
 out[:,:3]=[.91,1,9.81];out[:,13]=1
 for k,v in kw.items():out[:,CFG_KEYS.index(k)]=v
 return out
def rest(n=1,bend=.37,angle=.026,spread=.048):
 x=np.zeros((n,NA),np.float32)
 x[:,0]=angle
 for j,s in ((3,-1),(12,1)):
  x[:,j:j+9]=[-.5*bend, -s*spread, 0.,bend,-.5*bend,s*spread,.058,-s*.275,-.375]
 return x
def ensure(a,n,d,t=np.float32):
 a=np.require(a,t,['C','A'])
 if a.shape!=((n,d) if d else (n,)): raise ValueError((a.shape,n,d))
 return a
class Batch:
 def __init__(self,n=1,threads=None,iterations=12,corrections=3,hz=120):
  self.n=n;self.hz=hz;self.iterations=iterations;self.corrections=corrections
  self.out=np.zeros((n,NB,NF),np.float32)
  self.h=lib.create_batch(n,min(threads or int(os.getenv('FL_THREADS','6')),n),iterations,corrections)
  self.active=np.zeros(n,bool)
 def terrain(self,rows,mask=None):
  if HULL not in ('course','arena'):raise ValueError('Course collider requires FL_TRACK=1')
  profiles=np.require(rows,np.float32,['C','A'])
  assert profiles.shape==(self.n,32,4) and np.isfinite(profiles).all()
  valid=(profiles[:,:,1]-profiles[:,:,0])>.005
  if np.any(valid.sum(1)<2):raise ValueError('at least two slabs per course')
  if mask is not None:mask=ensure(mask,self.n,0,np.int32)
  lib.assign_terrain(self.h,profiles.ctypes.data,mask.ctypes.data if mask is not None else None)
  if not hasattr(self,'ground'):self.ground=profiles.copy()
  else:
   change=(mask!=0)if mask is not None else np.ones(self.n,bool)
   self.ground[change]=profiles[change]
 def traction(self,values):
  """Floor friction in each world, held until changed or reset."""
  if HULL!='grip':raise ValueError('adjustable friction requires FL_GRIP=1')
  if not self.active.all():raise ValueError('missing reset')
  value=ensure(values,self.n,0)
  if not np.isfinite(value).all() or (value<0.).any():raise ValueError('invalid floor coefficient')
  lib.set_floor_friction(self.h,value.ctypes.data)
  self.floor_friction=value.copy()
 def reset(self,cfg=None,start=None,mask=None):
  n=self.n
  c=ensure(cfg if cfg is not None else config(n),n,14)
  q=ensure(start if start is not None else rest(n),n,NA)
  if mask is not None:mask=ensure(mask,n,0,np.int32)
  assert np.all(c[:,1]>=0) and np.all(c[:,13]>0) and np.isfinite(q).all()
  lib.reset_batch(self.h,c.ctypes.data,q.ctypes.data,mask.ctypes.data if mask is not None else None,self.out.ctypes.data)
  if HULL=='grip':
   if not hasattr(self,'floor_friction'):self.floor_friction=np.zeros(n,'f')
   m=(mask!=0) if mask is not None else np.ones(n,bool)
   self.floor_friction[m]=c[m,0]
  self.active|=(mask!=0) if mask is not None else True
  return self.out
 def advance(self,targets=None,impulse=None,ticks=4):
  if not self.active.all():raise ValueError("missing reset")
  if targets is not None:targets=ensure(targets,self.n,NA)
  if impulse is not None:impulse=ensure(impulse,self.n,3)
  flag=lib.advance_batch(self.h,targets.ctypes.data if targets is not None else None,
      impulse.ctypes.data if impulse is not None else None,1./self.hz,ticks,self.out.ctypes.data)
  if flag:raise RuntimeError(('Jolt update error',flag))
  return self.out
 def close(self):
  if getattr(self,'h',None):lib.free_batch(self.h);self.h=None
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
 def __del__(self):self.close()
def up(z):
 q=z[...,3:7];return 1.-2.*(q[...,1]**2+q[...,2]**2)
def com(z):return (z[...,19:22]*MASS[:,None]).sum(-2)/MASS.sum()
