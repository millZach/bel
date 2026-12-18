"""Closed-loop ground recovery, discouraging loading the head and doing flips.
Uses the same sensors and rate commands as center. Trains new weights from noise.
"""
import center
from center import *
def judge(z,o,r):
 hip=z[:,0,2];head=r[:,17];u=o[:,6];uc=o[:,11]
 legs=z[:,[4,9],:3];sole=legs.mean(1)
 foot=.5*(o[:,98]+o[:,116]);footed=z[:,[4,9],13].sum(1)
 other=z[:,[0,1,2,3,5,6,7,8,10,11],13].max(1)
 hands=z[:,[6,11],13].sum(1)
 torso=z[:,1,13]
 speed=(r[:,3:6]**2).sum(1);omega=(o[:,15:21]**2).sum(1)
 width=np.linalg.norm(legs[:,1,:2]-legs[:,0,:2],axis=1)
 off=np.linalg.norm(sole[:,:2]-r[:,:2],axis=1)
 sides=np.linalg.norm(legs[:,:,:2]-r[:,None,:2],axis=2)
 feet=np.clip(r[:,10:12],0,1.2).mean(1)
 dz=np.clip(hip-sole[:,2],-.3,.85)
 standing=np.clip((hip-.54)/.46,0,1)
 under=np.exp(-4.*off*off-1.55*(width-.31)**2)
 ready=(hip>.87)&(uc>.80)&(u>.74)&(other==0)&(footed>0)
 stable=ready&(off<.20)&(speed<.39)&(footed==2)&(np.abs(o[:,15:21]).max(1)<.54)&(hip>.94)&(uc>.90)&(u>.85)
 # Height and support terms are useful throughout, including a push-up.
 lift=np.clip((head-.137)/.55,0.,1.)
 clearance=np.clip((z[:,1,2]-.17)/.39,0.,1.)
 spread=np.clip(sides-.174,0,1.25).mean(1)
 potential=1.94*hip+1.66*dz+.94*head-.47*feet-1.72*spread+1.01*under+.245*foot
 potential+=.79*lift+.36*clearance+.28*uc+.12*u+.45*standing*(.33*u+uc)
 # Avoid trading vertical posture for a head stand or a high-energy jump.
 upside=np.maximum(-uc,0)
 low=np.clip((.41-head)/.255,0,1.)
 potential-=1.61*upside+1.13*low*hip+.48*np.maximum(0,hip-head)
 quality=potential-.374*torso-.49*low*(1.-.3*hands)
 balance=np.exp(-.82*speed-.4*omega-2.1*(1.-u)-4*(1.-uc))
 joints=(o[:,28:49]**2).mean(1)
 quality+=.26*ready+.53*stable+standing*(.29*footed+.64*balance+.4*under-.36*joints)
 quality+=.16*hands*(1.-standing)*np.clip(hip+.15,.12,.73)+.125*footed
 effort=.0021*r[:,7]+.0000022*r[:,6]+.035*speed+.011*(o[:,49:70]**2).mean(1)
 effort+=.06*omega+standing*(.073*omega+.081*np.minimum(2.,r[:,8:10]**2).sum(1))+.043*joints
 quality-=np.minimum(2.1,effort)
 return potential,quality,ready,stable
if __name__=='__main__':
 import rise
 center.judge=judge
 rise.Rise=School;rise.validate=validation;rise.main()
