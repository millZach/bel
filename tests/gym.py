"""Evaluate a learned jump or backward rotation, with 120 Hz contact verification."""
import csv,argparse,json
from air import *
from replay import repeat,explain
from verify_batch import solve,power
from aerial import summary
def detail(f,task,z=None):
 if z is None:z=repeat(f,True)
 assert not np.any(f['impulse']) and np.min(f['mode'])==4 and abs(f['config'][2]-9.81)<1e-4
 g=z[:,[4,9],13]>.5;boot=g.sum(1)
 other=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)>.5
 air=~(other|(boot>0))&(np.maximum.accumulate(boot)>0)
 off,on,n=[int(x[0])for x in longest(air[None,:])]
 at=max(0,off-1)
 def rotation(part):return np.degrees(np.unwrap(backward(z[:,part])))
 a=rotation(0);b=rotation(1);r=.4*a+.6*b
 hip=z[:,0,2];uc=up(z[:,1]);uphip=up(z[:,0])
 rg=com(z)
 vel=np.linalg.norm((z[:,:,7:10]*MASS[None,:,None]).sum(1)/MASS.sum(),axis=1)
 stand=(hip>.90)&(uc>.88)&(uphip>.84)&(boot>0)&~other&(vel<.55)
 settle=(len(z)-1-(np.flatnonzero(~stand)[-1]if (~stand).any() else 0))/120.
 support=bool(boot[on]>=1 and not other[on])
 pair=bool(g[on:on+9].any(0).all() and g[max(0,off-9):off].any(0).all())
 q=dict(flight_seconds=n/120.,takeoff_s=off/120.,landing_s=on/120.,unsupported_frames=n,
     com_gain_m=float(rg[:,2].max()-rg[0,2]),airborne_rise_m=float(rg[at:on+1,2].max()-rg[at,2]),
     min_sole_peak_m=float(z[at:on+1,[4,9],14:16].min((1,2)).max()),feet_first=support,both_feet_within_75ms=pair,
     peak_gap_mm=float(z[:,:,22].max()*1000.),peak_torque_Nm=float(np.max(abs(z[:,:,16:19]))),contact_elsewhere=int(other.sum()),
     launch_angle=float(r[at]),landing_angle=float(r[on]),rotation_air_deg=float(r[on]-r[at]),
     pelvis_rotation_air_deg=float(a[on]-a[at]),chest_rotation_air_deg=float(b[on]-b[at]),
     final_rotation_deg=float(r[-1]-r[0]),min_chest_up=float(uc[at:on+1].min()),settled_seconds=float(settle),
     forward_m=float(-rg[-1,1]+rg[0,1]),lateral_m=float(rg[-1,0]-rg[0,0]),identical=True)
 q.update(power(z,f["config"]))
 vz=np.einsum('ij,j->i',z[:,:,9].astype('d'),MASS.astype('d'))/MASS.astype('d').sum()
 force=1.+(vz[1:]-vz[:-1]*(1.-.015/120.))*120./float(f['config'][2])
 after=slice(max(0,on-1),on+50)
 line=.5*(z[:,5,:3]+z[:,10,:3]-z[:,4,:3]-z[:,9,:3])
 body_line=np.rad2deg(np.unwrap(np.arctan2(line[:,1],line[:,2])))
 touch=np.flatnonzero(g[:off].any(1))
 launch_gaps=~g[1:off].any(1)
 later=(~g[on:].any(1))&(~other[on:])
 q.update(peak_landing_bw=float(force[after].max(initial=0)),takeoff_peak_bw=float(force[:off].max(initial=0)),
   landing_flex_m=float(rg[on,2]-rg[on:on+48,2].min()),
   boots_below_shoulder_m=float(line[on,2]),whole_body_turn_deg=float(body_line[on]-body_line[at]),
   other_air_seconds_before=float(launch_gaps.sum()/120.),
   first_support_s=float(touch[0]/120.) if len(touch) else None,
   secondary_air_s=float(later.sum()/120.),
   longest_second_flight_s=float(longest(later[None,:])[2][0]/120.),
   max_height_before_m=float(z[1:off,[4,9],14:16].min((1,2)).max(initial=0)),
   landing_velocity_mps=float(vz[max(0,on-1)]),
   landing_impulse_50ms_bw_s=float(force[max(0,on-1):on+5].sum()/120.))

 if n>3:
  vz=vz[at:on]
  fall=(vz[1:]-vz[:-1]*(1.-.015/120.))*120.
  q.update(flight_acceleration_mps2=float(fall.mean()),vertical_velocity_mps=float(vz[0]))
 else:q.update(flight_acceleration_mps2=None,vertical_velocity_mps=None)
 clean=(q["worst_excess_Nm"]<.02 and support and not other.any() and n>=36 and settle>=.50 and q['peak_gap_mm']<21.)
 flip=clean and q['rotation_air_deg']>267. and q['landing_angle']>312. and q['min_chest_up']<-.85 and 341.<q['final_rotation_deg']<379.
 jump=clean and pair and q['com_gain_m']>.2 and q['min_sole_peak_m']>.16
 q['certified']=bool(flip if task=='flip'else jump)
 return q
def run(path,name,n,seed,h,variation,threads,iterations=16,corrections=5):
 net,wt=Skill.read(path)
 with np.load(path)as p:task=str(p['task'])
 d=Path('evaluation')/name;d.mkdir(exist_ok=False,parents=True)
 rng=np.random.default_rng(seed);c=setups(n,rng,variation)
 c[0]=setups(1,rng,0.)[0] # The first demonstration is always nominal. Report it separately.
 with Batch(n,threads,iterations,corrections)as b:r=perform(b,net,wt,c,h,True)
 m=evaluate(r['state'],r['desired'],task)
 rows=[dict(id=i,**summary(m,i))for i in range(n)]
 with (d/'trials.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 out=dict(network=path,task=task,iterations=iterations,corrections=corrections,seed=seed,count=n-1,steps=h,variation=variation,geometry=HULL,passed=int(m['success'][1:].sum()),n_stable=int(m['stable'][1:].sum()),n_ground=int(m['body'][1:].sum()),clips={})
 print(path,task,'randomized',out['passed'],'of',n-1,'stable',out['n_stable'],'body impacts',out['n_ground'])
 states=solve(r,threads)
 details=[dict(id=i,**detail(episode(r,i),task,z))for i,z in enumerate(states)]
 with (d/'substeps.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=details[0].keys());w.writeheader();w.writerows(details)
 out['certified']=sum(x['certified']for x in details[1:])
 out['strict_stable']=sum(x['settled_seconds']>=.5 for x in details[1:])
 out['strict_nonboot']=sum(bool(x['contact_elsewhere'])for x in details[1:])
 out['certified_bilateral']=sum(x['certified'] and x['both_feet_within_75ms']for x in details[1:])
 out['strict_replays']=len(states)
 out['max_excess_Nm']=max(x['worst_excess_Nm']for x in details)
 print('120Hz replays',len(states),'certified',out['certified'],'bilateral',out['certified_bilateral'],'nonboot',out['strict_nonboot'],'excess_Nm',out['max_excess_Nm'])
 for title,i in [('nominal',0),('first',1),('lowest',int(np.argmin(m['score']))),('top',int(np.argmax(m['score'])))]:
  q=episode(r,i);p=detail(q,task);assert dict(id=i,**p)==details[i];out['clips'][title]=p
  write(d/(title+'.npz'),r,i,model=path,slot=i)
  print(title,'certified',p['certified'],'rise',round(p['com_gain_m'],2),'air',round(p['flight_seconds'],2),'turn',round(p['rotation_air_deg'],1),'total',round(p['final_rotation_deg'],1),'feet',p['feet_first'],'held',round(p['settled_seconds'],2),'s, gap',round(p['peak_gap_mm'],1),'mm')
 (d/'report.json').write_text(json.dumps(out,indent=2,default=float)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('name');p.add_argument('--n',type=int,default=97)
 p.add_argument('--seed',type=int,default=482706);p.add_argument('--h',type=int,default=121)
 p.add_argument('--variation',type=float,default=1.);p.add_argument('--threads',type=int,default=5)
 p.add_argument('--iterations',type=int,default=16);p.add_argument('--corrections',type=int,default=5)
 run(**vars(p.parse_args()))
