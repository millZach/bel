"""Inspect actual contact histories at 120 Hz after replaying the servo commands.
Keep these diagnostics separate from the locked 30 Hz recovery score.
"""
from verify_batch import solve,power
from body import up
import numpy as np

def review(group,rows,threads):
 hz=int(group['settings'][0,1])
 sub=hz//int(group['settings'][0,0])
 z=solve(group,threads)
 for index,(samples,row) in enumerate(zip(z,rows)):
  drives=power(samples,group['config'][index])
  assert drives['worst_excess_Nm']<.02 and np.isfinite(samples).all()
  mode=group['mode'][index]
  after_hit=(samples[:,[0,1],13]>.5).any(1)
  first=np.flatnonzero(after_hit)
  switch=np.flatnonzero((mode[1:]==0)&(mode[:-1]>=2))+1
  origin=np.flatnonzero(mode>=2)
  bumped=bool(len(switch) and after_hit[(switch[0]-1)*sub+1:].any())
  hip=samples[:,0];chest=samples[:,1]
  feet=samples[:,[4,9],13].sum(1)
  clear=(samples[:,[0,1,2,3,5,6,7,8,10,11],13]<.5).all(1)
  upright=(hip[:,2]>.86)&(up(hip)>.72)&(up(chest)>.70)&clear
  final=bool(upright[-hz//2:].all())
  last_gap=float(samples[:,:,22].max()*1000)
  row.update(**drives,exact_120Hz=1,first_torso_s=float(first[0])/hz if len(first) else -1.,
   most_joint_separation_mm=last_gap,first_controller=int(mode[origin[0]]) if len(origin)else 0,
   standing_120Hz=int(final),body_returned_120Hz=int(bumped),
   flight_s=float(np.sum((feet==0)&clear))/hz,resumed_120Hz=int(row['resumed'] and final and not bumped and len(first)>0))
 col=lambda v:np.array([x[v]for x in rows])
 return dict(replayed=int(len(z)),commands=int(len(z)*(group['desired'].shape[1]-1)),
             states_120Hz=int(len(z)*(len(z[0])-1)),resumed_checked=int(col('resumed_120Hz').sum()),
             torque_excess_Nm=float(col('worst_excess_Nm').max()),joint_separation_mm=float(col('most_joint_separation_mm').max()),
             front_used=int((col('first_controller')==2).sum()),back_used=int((col('first_controller')==3).sum()))

def compare(group, repeated, impulse, delay, blend):
 """Confirm the two-second push, the settling window, and command replay."""
 from env import rest, BASE
 n, frames = group['mode'].shape
 for name in group:
  assert np.array_equal(group[name], repeated[name]), name
 expected = np.zeros_like(group['impulse'])
 expected[:, 61] = impulse
 assert np.array_equal(expected, group['impulse'])
 assert np.array_equal(group['desired'][:, 0], rest(n))
 assert (group['settings'][:, :2] == [30, 120]).all()
 mode = group['mode']
 assert not mode[:, 0].any()
 contact = group['state'][:, :-1, [0,1], 13].max(2) > .5
 trigger = (mode[:, :-1] == 0) & (mode[:, 1:] > 0)
 assert np.array_equal(trigger, (mode[:, :-1] == 0) & contact)
 wait = mode[:, 1:] == 1
 duration = np.zeros_like(wait)
 for j in range(min(delay, frames-1)):
  duration[:, j:] |= trigger[:, :frames-1-j]
 assert np.array_equal(wait, duration)
 previous = group['desired'][:, :-1][wait]
 assert np.array_equal(previous + blend*(BASE - previous), group['desired'][:, 1:][wait])
 assert not group['raw'][:, 1:][wait].any()
 return dict(checked_joint_requests=n*(frames-1)*21, settling_requests=int(wait.sum()*21),
             push_step=60, closed_loop_trials=n)
