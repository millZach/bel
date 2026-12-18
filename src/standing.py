"""Learn a single takeoff from standing. Penalize a preliminary hop,
downward impact speed, twisting, drift and delayed loss of balance.
"""
import numpy as np
import aerial,tuck,land
from body import MASS,up,com

def trial(z,act,task,phase=1.):
 r=tuck.criterion(z,act,task,phase) if task=='flip' else land.compliant(z,act,task,phase)
 n,T=z.shape[:2];t=np.arange(T)[None,:];i=np.arange(n)
 a=r['launch'];b=r['land'];j=np.maximum(0,a-1)
 c=com(z)
 g=z[:,:,[4,9],13].sum(2)
 lower=z[:,:,[4,9],14:16].min((2,3))
 before=(t<a[:,None])&(t>0)
 gap=(g==0)&before
 # A one-tick initial boot contact can be missed at the 30 Hz logging
 # cadence. Count every earlier interval, even before the first logged hit.
 rebound=(g==0)&(t>b[:,None])&(t<=b[:,None]+13)
 # Measure motion around the initial spot and shut down the common
 # search loophole of gathering energy by bouncing before the real jump.
 extra=gap.sum(1)
 high=np.where(gap,lower,0.).max(1)
 upon=np.linalg.norm(c[i,j,:2]-c[:,0,:2],axis=1)
 drift=np.linalg.norm(c[i,b,:2]-c[:,0,:2],axis=1)
 first_step=np.maximum(0.,np.abs(z[:,:,[4,9],1]-z[:,0:1,[4,9],1])-.21)
 step=np.max(first_step*before[:,:,None],axis=(1,2))
 landing=(t>=b[:,None])&(t<=b[:,None]+12)
 vz=np.einsum('ijk,k->ij',z[:,:,:,9],MASS)/MASS.sum()
 force=1.+np.diff(vz,axis=1)*30/9.81
 impact=np.clip(np.where(landing[:,1:],force,0.).max(1),0.,40.)
 sink=np.clip(c[i,b,2]-np.where(landing,c[:,:,2],4.).min(1),0.,.42)
 quiet=np.exp(-.066*np.maximum(0.,impact-3.2)**2)
 good_spring=np.exp(-25.*(sink-.21)**2)
 tilt=np.exp(-.32*np.square(z[i,b,1,10])-1.26*np.square(z[i,b,0,12]))
 two=(g[i,j]>=2)&((g[i,b]>=2)|(g[i,np.minimum(b+1,T-1)]>=2))
 repeat=(rebound.sum(1)>.0)
 # The sample before recovery can be very dynamic. Sustained quiet
 # support in the last second is more useful than a lucky final frame.
 upright=up(z[:,:,1])>.86
 feet=(g>0)&(z[:,:,0,2]>.9)&upright
 later=feet[:,-28:].mean(1)
 finish=.85*later+1.45*r['end']+1.18*r['stable']
 power=np.minimum(1.,np.abs(np.diff(act,axis=1))).mean((1,2))
 change=.15+phase*.85
 loss=.32*extra+4.75*high+1.65*(extra>1)+1.45*step+1.35*np.maximum(0.,upon-.17)
 if task=='flip':
  turned=np.clip((r['rotation']-3.97)*1.13,0.,1.)
  centered=np.exp(-6.*(r['land_angle']-6.23)**2)
  reset=np.exp(-4.*(r['axis_turn']-5.98)**2)
  effort=np.clip((r['height']-.85)*4.,0.,1.35)
  reward=turned*(.8*two+.8*reset+1.15*centered+finish)
  reward+=turned*r['feet']*(.41*tilt+1.69*quiet+.65*good_spring+.82*(~repeat)+.65*later)
  reward-=.92*effort+.75*np.maximum(0.,drift-.62)+2.8*power
  reward-=48.*np.maximum(0.,r['gap']-.008)
  r['score']+=reward*(.58+.42*change)-loss
  r['success']&=(extra<=1)&(r['axis_turn']>4.45)&(r['land_angle']<6.9)
 else:
  r['score']+=.7*quiet+.5*good_spring+.4*finish+.7*two-.44*repeat-loss
  r['success']&=extra<=1
 r.update(prior_air_steps=extra,landing_impact=impact,absorption=sink,paired=two,hop=high,ground_drift=drift)
 return r
if __name__=='__main__':
 aerial.evaluate=trial
 aerial.main()
