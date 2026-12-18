"""Replay recorded servo commands with no controller and no repositioning.

Motor outputs at 30 Hz are held for four 120 Hz physics solves. Compare all
stored states. Estimate net ground reaction from changes in total linear
momentum. This is not a load cell or an individual contact-force measurement.
"""
from body import *
import json,sys,argparse
def repeat(f,substeps=False,threads=1):
 assert 'settings' in f and len(f['config'].shape)==1
 assert str(f.get('geometry','stride'))==HULL,('select correct geometry with FL_ARMOR',HULL,f.get('geometry'))
 fps,hz,it,co=map(int,f['settings'])
 with Batch(1,threads=threads,iterations=it,corrections=co,hz=hz) as b:
  if 'terrain' in f:b.terrain(f['terrain'][None])
  state=b.reset(f['config'][None],f['desired'][0:1]);seq=[state[0].copy()]
  for t,(target,impulse,mode) in enumerate(zip(f['desired'][1:],f['impulse'][1:],f['mode'][1:]),1):
   if 'floor_friction' in f:b.traction(f['floor_friction'][t:t+1])
   for i in range(hz//fps if substeps else 1):
    sol=b.advance(None if mode==-1 else target[None],impulse[None] if i==0 else None,ticks=1 if substeps else hz//fps)
    seq.append(sol[0].copy())
 z=np.stack(seq);actual=z[::hz//fps] if substeps else z
 match=np.array_equal(f['state'],actual)
 if not match:
  x=np.max(np.abs(f['state']-actual),axis=(1,2))
  raise ValueError(('replay did not match',x.max(),np.nonzero(x)[0][:8]))
 return z
def explain(f):
 c=f['config'];fps,hz,it,co=map(int,f['settings']);mass=MASS.astype('d')*float(c[13])
 z=repeat(f,True).astype('d');p=np.einsum('j,tjk->tk',mass,z[:,:,7:10])
 dv=np.diff(p,axis=0)
 expected=p[:-1]*(1.-.015/hz)
 expected[:,2]-=c[2]*mass.sum()/hz
 expected[::hz//fps]+=f['impulse'][1:]
 estimate=(p[1:]-expected)*hz
 ground=z[1:,:,13].max(1)>.5
 torso=z[1:,1,13]>.5
 # Quantify free-flight residual separately as a sanity check on this estimate.
 t=np.arange(1,len(z))/hz
 mode=np.repeat(f['mode'][1:],hz//fps)
 bw=c[2]*mass.sum()
 def peak(mask):
  if not mask.any():return None
  k=int(np.argmax(np.where(mask,estimate[:,2],-np.inf)))
  return dict(time_s=round(float(t[k]),4),vertical_N=round(float(estimate[k,2]),2),body_weights=round(float(estimate[k,2]/bw),3),contact=[PARTS[j] for j in np.nonzero(z[k+1,:,13])[0]])
 q=z[:,1,3:7];w,x,y,v=q.T
 uz=1.-2.*(x*x+y*y);back=2*(x*w+y*v)
 head=z[:,1,2]+.477*uz-.015*back
 return dict(replay_equal=True,physics_hz=hz,servo_hz=fps,frames=len(f['state']),initial_placements=1,
  mass_kg=round(float(mass.sum()),4),impulse_Ns=np.round(f['impulse'].sum(0),4).tolist(),
  peak=peak(ground),peak_torso_down=peak(torso),peak_getting_up=peak(ground&(mode>=2)),
  min_head_height_m=round(float(head.min()),5),min_head_when_rising_m=round(float(head[1:][mode>=2].min()),5)if np.any(mode>=2)else None,
  min_chest_up=round(float(uz.min()),5),worst_joint_gap_mm=round(float(1000.*z[:,:,22].max()),5),
  peak_torque_Nm=round(float(np.abs(z[:,:,16:19]).max()),3),
  freeflight_residual_N=round(float(np.linalg.norm(estimate[~ground],axis=1).max()),3) if np.any(~ground) else None)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('clip',nargs='+');p.add_argument('--save');args=p.parse_args()
 records={}
 for k in args.clip:
  with np.load(k)as f:records[k]=explain(dict(f))
  print(k,records[k])
 if args.save:Path(args.save).write_text(json.dumps(records,indent=2)+'\n')
