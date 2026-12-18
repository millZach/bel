"""Reward whole-body inversion rather than a backward sweep of the chest.
A compact mass distribution increases angular velocity in the air. The search
is free to discover how to reduce it. Neither poses nor reference timings are
supplied to the policy.
"""
import aerial
from air import *
def criterion(z,act,task='flip',phase=1.):
 assert task=='flip'
 m=evaluate(z,act,task,phase)
 n,T=z.shape[:2];s=np.arange(T)[None,:];i=np.arange(n)
 a=m['launch'];b=m['land'];j=np.maximum(0,a-1)
 fly=(s>=a[:,None])&(s<b[:,None])
 y=com(z)
 rel=z[:,:,:,19:22]-y[:,:,None,:]
 inertia=(np.square(rel[:,:,:,1:3]).sum(3)*MASS[None,None,:]).sum(2)
 spin=((rel[:,:,:,2]*z[:,:,:,8]-rel[:,:,:,1]*z[:,:,:,9])*MASS[None,None,:]).sum(2)
 vz=np.einsum('ijk,k->ij',z[:,:,:,9],MASS)/MASS.sum()
 # Point-mass portion of angular momentum, averaged over the first
 # samples after physical release. No motor or force acts on the root.
 early=fly&(s<=a[:,None]+4)
 momentum=np.sum(early*spin,1)/np.maximum(1,early.sum(1))
 elev=np.clip(vz[i,a],0.,4.35)
 ballistic=np.clip((momentum*elev)/300.,-.25,1.17)
 airborne=np.clip(m['rotation'],-1.,5.95)
 flip=np.clip(m['land_angle'],-.35,6.42)
 # Measure compactness, whole-body orientation, and relative positions of
 # both boots and shoulders. Clipping limits reward from an over-rotation.
 boot=.5*(z[:,:,4,:3]+z[:,:,9,:3])
 shoulder=.5*(z[:,:,5,:3]+z[:,:,10,:3])
 line=shoulder-boot
 axis=np.unwrap(np.arctan2(line[:,:,1],line[:,:,2]),axis=1)
 turn=axis[i,b]-axis[i,j]
 tuck=np.exp(-.093*np.maximum(0.,inertia-4.35)**1.65)
 spinup=np.sum(tuck*fly,1)/np.maximum(1,fly.sum(1))
 compact=np.max(tuck*fly,1)
 upside=np.minimum(1.,np.maximum(0.,-line[:,:,2]*fly).max(1)*1.7)
 inverted=np.maximum(0.,np.where(fly,-up(z[:,:,1]),0.).max(1))
 # Amount of the body still above the boots on landing. A face plant
 # leaves the arms and helmet below the feet and receives little reward.
 centered=np.exp(-3.9*(boot[i,b,1]-y[i,b,1])**2)
 feet=np.clip((line[i,b,2]+.18)/1.16,0.,1.)
 low=np.clip(z[i,b,0,2]-.12,0.,.93)
 depth=np.clip((y[i,b,2]-.16)/.74,0.,1.)
 near=np.clip((np.minimum(m['land_angle'],turn)-3.)/2.,0.,1.)
 primary=2.05*np.clip(turn,-.55,6.31)+.84*flip+.73*airborne
 primary+=.83*inverted+.95*upside+.0308*np.clip(momentum,0.,94.)
 primary+=3.32*ballistic+.74*elev+1.4*np.minimum(.83,m['height'])
 primary+=1.42*spinup+1.33*compact
 primary+=near*(2.42*m['feet']+1.28*feet+low+depth+1.15*centered+.94*up(z[i,b,1]))
 primary+=near*((1.95+phase)*m['end']+1.54*m['stable']+1.12*~m['body'])
 bad=z[:,:,[0,1,2,3,5,6,7,8,10,11],13].max(2)>.5
 earlyhit=(bad&(s<a[:,None])).any(1)
 runup=(z[:,:,[4,9],13].max(2)<.5)&(s<a[:,None]-1)&(s>2)
 primary-=.95*np.maximum(0.,turn-6.46)+.83*np.maximum(0.,m['land_angle']-6.58)
 primary-=2.6*np.maximum(0.,m['launch_angle']-.97)+.81*np.maximum(0.,-.25-m['launch_angle'])
 primary-=4.5*earlyhit+.056*runup.sum(1)+.44*np.maximum(0.,m['distance']-.94)+44.*np.maximum(0.,m['gap']-.011)
 primary-=.8*np.mean(np.square(np.diff(act,axis=1)),axis=(1,2))
 m.update(score=primary,momentum=momentum,ballistic=ballistic,compact=compact,axis_turn=turn)
 return m
if __name__=='__main__':
 aerial.evaluate=criterion
 aerial.main()
